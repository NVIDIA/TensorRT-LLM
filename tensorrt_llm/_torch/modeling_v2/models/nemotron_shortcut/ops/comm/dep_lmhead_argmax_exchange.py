# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for DEP LMHead split-V argmax + Lamport P2P exchange."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.dep_lamport import DepLmHeadLamport
from ...kernels.comm.dep_lamport import dep_lmhead_argmax_exchange as _launch


class DepLmHeadArgmaxExchange(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (
        Cell(why="DEP LMHead greedy argmax split-8", spec=dict(rows=2, vocab_shard=256)),
        Cell(why="DEP LMHead greedy argmax split-1", spec=dict(rows=32, vocab_shard=256)),
    )

    def __call__(
        self,
        shard_out: torch.Tensor,
        lam: DepLmHeadLamport,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _launch(shard_out, lam, out=out)

    def reference(self, rank_shards: Sequence[torch.Tensor], rank: int) -> torch.Tensor:
        """Compute global greedy argmax over all ranks' vocabulary shards for `rank`'s rows.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' shards, so the reference takes per-rank shards and the target rank index.
        Matches `torch.argmax` semantics: any NaN wins over finite values, and ties pick the
        smallest global vocabulary index.
        """
        world = len(rank_shards)
        m = rank_shards[0].shape[0] // world
        s0, s1 = rank * m, (rank + 1) * m
        full = torch.cat([shard[s0:s1] for shard in rank_shards], dim=1)
        return full.argmax(dim=-1).to(torch.int32)

    def is_valid(
        self,
        shard_out: torch.Tensor,
        lam: DepLmHeadLamport,
        out: torch.Tensor | None = None,
    ) -> None:
        assert shard_out.is_cuda and shard_out.ndim == 2
        assert shard_out.dtype in (torch.bfloat16, torch.float16, torch.float32)
        assert shard_out.shape[0] % lam.world == 0
        rows = shard_out.shape[0] // lam.world
        assert shard_out.shape[1] == lam.vocab_shard and 0 < rows <= lam.max_rows
        if out is not None:
            assert (
                out.is_cuda
                and out.dtype == torch.int32
                and out.is_contiguous()
                and out.shape == (rows,)
            )


dep_lmhead_argmax_exchange = DepLmHeadArgmaxExchange()
