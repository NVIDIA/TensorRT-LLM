# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for DEP LMHead Lamport AllToAll + transpose."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.dep_lamport import DepLmHeadLamport
from ...kernels.comm.dep_lamport import dep_lmhead_alltoall_transpose as _launch


class DepLmHeadAlltoallTranspose(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (
        Cell(
            why="DEP LMHead BF16 A2A transpose",
            spec=dict(rows=4, vocab_shard=128, dtype=torch.bfloat16),
        ),
        Cell(
            why="DEP LMHead FP32 A2A transpose",
            spec=dict(rows=4, vocab_shard=128, dtype=torch.float32),
        ),
    )

    def __call__(self, shard_out: torch.Tensor, lam: DepLmHeadLamport) -> torch.Tensor:
        return _launch(shard_out, lam)

    def reference(self, rank_shards: Sequence[torch.Tensor], rank: int) -> torch.Tensor:
        """Assemble the full vocabulary logits for `rank`'s rows from all ranks' shards.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' shards, so the reference takes per-rank shards and the target rank index.
        """
        world = len(rank_shards)
        m = rank_shards[0].shape[0] // world
        s0, s1 = rank * m, (rank + 1) * m
        return torch.cat([shard[s0:s1] for shard in rank_shards], dim=1)

    def is_valid(self, shard_out: torch.Tensor, lam: DepLmHeadLamport) -> None:
        assert lam.a2a is not None
        assert shard_out.is_cuda and shard_out.ndim == 2
        assert shard_out.dtype in (torch.bfloat16, torch.float16, torch.float32)
        assert shard_out.shape[0] % lam.world == 0
        rows = shard_out.shape[0] // lam.world
        assert shard_out.shape[1] == lam.vocab_shard
        assert lam.fits_rows(rows, shard_out.element_size())
        assert (shard_out.shape[1] * shard_out.element_size()) % 4 == 0


dep_lmhead_alltoall_transpose = DepLmHeadAlltoallTranspose()
