# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vocab-parallel token embedding lookup in one Triton kernel (``_masked_embedding_gather``).

Call signature::

    masked_embedding_gather(input_ids, weight, vocab_start_index=0) -> out

``weight`` is this rank's shard ``[vocab_local, hidden]`` holding global rows
``[vocab_start_index, vocab_start_index + vocab_local)``; ids outside that range read as +0.0 rows, so summing the
shards' outputs over the TP group (an all-reduce, the caller's) yields the full lookup. With ``vocab_start_index=0``
and the whole table it is the unsharded lookup. Output ``input_ids.shape + (hidden,)`` in the table's dtype.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.kernels._masked_embedding_gather import (
    masked_embedding_gather as _gather,
)

#: Qwen3.5-27B: vocab 248320, hidden 5120; a TP4 shard holds 62080 rows.
VOCAB, HIDDEN, TP = 248320, 5120, 4


class MaskedEmbeddingGather(OpWrapper):
    """`out[..., :] = weight[input_ids[...] - vocab_start_index, :]` for ids inside this rank's shard, a +0.0 row
    otherwise. Rows are bit copies of the table; no input is modified."""

    ARCHS = frozenset({Arch.SM_120})

    # spec: tokens; shard (rank in 0..3 of the TP4 vocab split); ids ("random" | "edges").
    CELLS: tuple[Cell, ...] = (
        Cell(why="decode 1 token, rank 0 shard", spec=dict(tokens=1, shard=0, ids="random")),
        Cell(why="decode 128 tokens, rank 3 shard", spec=dict(tokens=128, shard=3, ids="random")),
        Cell(
            why="shard edges and out-of-vocab ids read as zero rows",
            spec=dict(tokens=16, shard=1, ids="edges"),
        ),
        Cell(
            why="prefill 8192 tokens, rank 2 shard", spec=dict(tokens=8192, shard=2, ids="random")
        ),
    )

    note = """
    Metadata consumed: the step's input ids. One Triton program per (token, 1024-column block), 4 warps.
    Preconditions: integer ids on the table's device; a 2-D table with unit column stride (is_valid).
    Numerics: a gather; bitwise the masked F.embedding chain of the legacy vocab-parallel embedding.
    """

    def __call__(
        self, input_ids: torch.Tensor, weight: torch.Tensor, vocab_start_index: int = 0
    ) -> torch.Tensor:
        return _gather(input_ids, weight, vocab_start_index, vocab_start_index + weight.shape[0])

    def reference(
        self, input_ids: torch.Tensor, weight: torch.Tensor, vocab_start_index: int = 0
    ) -> torch.Tensor:
        local = input_ids.long() - vocab_start_index
        valid = (local >= 0) & (local < weight.shape[0])
        rows = torch.where(valid, local, torch.zeros_like(local))
        return torch.nn.functional.embedding(rows, weight).masked_fill(~valid.unsqueeze(-1), 0)

    def is_valid(
        self, input_ids: torch.Tensor, weight: torch.Tensor, vocab_start_index: int = 0
    ) -> None:
        assert not input_ids.dtype.is_floating_point, (
            f"input_ids must be integer, got {input_ids.dtype}"
        )
        assert weight.stride(-1) == 1, "the table's hidden dim must be contiguous"


masked_embedding_gather = MaskedEmbeddingGather()
