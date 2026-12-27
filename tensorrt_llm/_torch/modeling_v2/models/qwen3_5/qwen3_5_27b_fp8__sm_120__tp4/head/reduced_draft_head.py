# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Greedy draft tokens over a reduced vocabulary.

A draft token is only a proposal: the target verifies every token against its full vocabulary, so drafting over
a subset of the token ids leaves the emitted tokens those of the target and can only change how many drafts are
accepted. Each TP rank keeps the rows of its own LM-head shard that belong to the subset (ids are dealt round-robin
to ranks, so every rank reads the same number of rows even if the subset sits inside one shard), and the draft
projection reads about ``len(ids) / vocab`` of the head.

The head takes the communication it needs as a callable (``all_gather``: concatenate each rank's tensor along dim 0),
so it has no dependency on how the model communicates.
"""

from __future__ import annotations

import json
import os
from typing import Callable, Optional, Sequence

import torch

# Draft ids and logits travel together in one float32 tensor; float32 holds integers exactly below 2**24.
MAX_VOCAB_ID_EXCLUSIVE = 1 << 24

AllGather = Callable[[torch.Tensor], torch.Tensor]


def load_draft_vocab(path: str, vocab_size: int) -> list[int]:
    """Read and validate the JSON list of global token ids at ``path``."""
    if not os.path.isfile(path):
        raise ValueError(f"draft_vocab_file {path!r} does not exist")
    with open(path) as f:
        ids = json.load(f)
    return validate_draft_vocab(ids, vocab_size)


def validate_draft_vocab(ids: object, vocab_size: int) -> list[int]:
    """``ids`` must be a non-empty list of unique ints in ``[0, vocab_size)``, all below 2**24."""
    if not isinstance(ids, list) or not ids:
        raise ValueError("draft vocabulary must be a non-empty JSON list of token ids")
    if vocab_size > MAX_VOCAB_ID_EXCLUSIVE:
        raise ValueError(
            f"vocabulary of {vocab_size} ids exceeds the supported {MAX_VOCAB_ID_EXCLUSIVE}"
        )
    # bool is an int subclass; a True/False entry is a malformed file, not token 1/0.
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        raise ValueError("draft vocabulary entries must be integers")
    if min(ids) < 0 or max(ids) >= vocab_size:
        raise ValueError(f"draft vocabulary ids must lie in [0, {vocab_size})")
    if len(set(ids)) != len(ids):
        raise ValueError("draft vocabulary ids must be unique")
    return ids


def check_head_weight(weight: torch.Tensor, tp_size: int, vocab_size: int) -> None:
    """The head must be a plain vocabulary-sharded bf16/fp16 matrix: rank ``r`` holds rows ``[r*S, (r+1)*S)``."""
    if weight.dim() != 2 or weight.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"reduced draft head needs a bf16/fp16 [rows, hidden] weight, got {weight.dtype} {tuple(weight.shape)}"
        )
    if weight.shape[0] * tp_size < vocab_size:
        raise ValueError(
            f"head shard of {weight.shape[0]} rows x tp {tp_size} does not cover vocabulary {vocab_size}"
        )


class ReducedVocabDraftHead:
    """Greedy sampler over ``ids`` for one TP rank's LM-head shard ``weight`` ``[shard, hidden]``."""

    def __init__(
        self,
        weight: torch.Tensor,
        ids: Sequence[int],
        *,
        tp_rank: int,
        tp_size: int,
        vocab_size: int,
        all_gather: Optional[AllGather] = None,
    ) -> None:
        ids = validate_draft_vocab(list(ids), vocab_size)
        if len(ids) < tp_size:
            # Rank r serves ids[k] for k % tp == r; a rank without ids fails its first greedy step while the
            # other ranks wait in the all-gather.
            raise ValueError(f"{len(ids)} draft ids cannot cover {tp_size} tensor-parallel ranks")
        check_head_weight(weight, tp_size, vocab_size)
        if tp_size > 1 and all_gather is None:
            raise ValueError("tp_size > 1 needs an all_gather")
        self.rank = tp_rank if tp_size > 1 else 0
        self.tp_size = tp_size
        self._all_gather = all_gather
        shard = weight.shape[0]
        # Rank r serves ids[k] for k % tp == r. The rows come from the owning ranks through one all-gather,
        # at load time (never in forward).
        per_rank = [
            sorted(i for i in ids if r * shard <= i < (r + 1) * shard) for r in range(tp_size)
        ]
        pad = max(len(x) for x in per_rank)
        lo = self.rank * shard
        mine_all = per_rank[self.rank] or [lo]
        rows = mine_all + [mine_all[0]] * (pad - len(mine_all))
        contrib = weight.index_select(
            0, torch.tensor(rows, dtype=torch.int64, device=weight.device) - lo
        )
        gathered = all_gather(contrib) if tp_size > 1 else contrib
        slot = {}
        for r in range(tp_size):
            for k, gid in enumerate(per_rank[r]):
                slot[gid] = r * pad + k
        mine = [gid for k, gid in enumerate(ids) if k % tp_size == self.rank]
        self.m = len(mine)
        self.global_ids = torch.tensor(mine, dtype=torch.int64, device=weight.device)
        sel = torch.tensor([slot[g] for g in mine], dtype=torch.int64, device=weight.device)
        self.weight = gathered.index_select(0, sel).contiguous()

    def tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Greedy draft tokens ``[rows]`` int32 (global vocabulary ids) of ``[rows, hidden]``."""
        logits = torch.matmul(hidden_states, self.weight.t())
        val, idx = logits.float().max(dim=-1)
        gid = self.global_ids[idx]
        if self.tp_size == 1:
            return gid.to(torch.int32)
        packed = torch.stack([val, gid.float()], dim=-1)
        gathered = self._all_gather(packed).view(self.tp_size, -1, 2)
        best = gathered[..., 0].argmax(dim=0)
        winner = gathered[best, torch.arange(best.shape[0], device=best.device), 1]
        return winner.to(torch.int32)

    def sample(
        self, hidden_states: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Tokens, copied into ``out`` when given."""
        tokens = self.tokens(hidden_states)
        if out is None:
            return tokens
        out.copy_(tokens)
        return out
