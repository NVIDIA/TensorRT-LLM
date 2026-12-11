# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Greedy draft tokens over a reduced vocabulary (opt-in via ``draft_vocab_file``).

A draft token is only a proposal: the target verifies every token, so choosing it
over the most frequent ``V`` token ids leaves the emitted tokens those of the
target and can only change how many drafts are accepted. Each TP rank keeps the
rows of its own LM-head shard that belong to the subset, so the draft projection
reads about ``V / vocab`` of the head instead of all of it. Enabled with
the ``draft_vocab_file`` of the speculative config (a JSON list of global token ids).
"""

from __future__ import annotations

import json
import os
from typing import Optional

import torch

from tensorrt_llm.logger import logger

from ..distributed import allgather

_MAX_EXACT_ID = 1 << 24  # ids travel as float32 through the TP all-gather


class ReducedVocabDraftHead:
    def __init__(self, lm_head, ids: list) -> None:
        weight = lm_head.weight
        shard = lm_head.out_features
        tp_size = lm_head.tp_size
        self.rank = lm_head.tp_rank if tp_size > 1 else 0
        self.tp_size = tp_size
        self.mapping = lm_head.mapping
        # Rank r serves ids[k] for k % tp == r, so every rank reads the same number of rows even
        # when the subset sits in one rank's vocabulary shard. The rows come from the owning ranks
        # through one all-gather at load time.
        per_rank = [sorted(i for i in ids if r * shard <= i < (r + 1) * shard) for r in range(tp_size)]
        pad = max(len(x) for x in per_rank)
        lo = self.rank * shard
        mine_all = per_rank[self.rank]
        rows = (mine_all or [lo]) + [(mine_all or [lo])[0]] * (pad - len(mine_all))
        contrib = weight.index_select(0, torch.tensor(rows, dtype=torch.int64, device=weight.device) - lo)
        gathered = allgather(contrib, self.mapping, dim=0) if tp_size > 1 else contrib
        slot = {}
        for r in range(tp_size):
            for k, gid in enumerate(per_rank[r]):
                slot[gid] = r * pad + k
        mine = [gid for k, gid in enumerate(ids) if k % tp_size == self.rank]
        self.m = len(mine)
        self.global_ids = torch.tensor(mine, dtype=torch.int64, device=weight.device)
        sel = torch.tensor([slot[g] for g in mine], dtype=torch.int64, device=weight.device)
        self.weight = gathered.index_select(0, sel).contiguous()
        del gathered, contrib
        logger.info(
            f"Reduced draft vocab: {len(ids)} ids, rank {self.rank} keeps {self.m} rows "
            f"({self.weight.numel() * self.weight.element_size() >> 20} MiB of "
            f"{weight.numel() * weight.element_size() >> 20} MiB)"
        )

    def tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Greedy draft tokens ``[rows]`` int32 (global vocabulary ids) of ``[rows, hidden]``."""
        logits = torch.matmul(hidden_states, self.weight.t())
        val, idx = logits.float().max(dim=-1)
        gid = self.global_ids[idx]
        if self.tp_size == 1:
            return gid.to(torch.int32)
        packed = torch.stack([val, gid.float()], dim=-1)  # ids < 2**24 are exact in float32
        gathered = allgather(packed, self.mapping, dim=0).view(self.tp_size, -1, 2)
        best = gathered[..., 0].argmax(dim=0)
        winner = gathered[best, torch.arange(best.shape[0], device=best.device), 1]
        return winner.to(torch.int32)

    def sample(self, hidden_states: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Same contract as the other greedy draft heads: tokens, copied into ``out`` when given."""
        tokens = self.tokens(hidden_states)
        if out is None:
            return tokens
        out.copy_(tokens)
        return out


def load_ids(path: str, vocab_size: int) -> list:
    """Read and validate the id list: a file holding a JSON list of unique ints in [0, vocab_size)."""
    if not os.path.isfile(path):
        raise ValueError(f"draft_vocab_file {path!r} does not exist or is not a file")
    with open(path) as f:
        ids = json.load(f)
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"draft_vocab_file {path!r} must hold a non-empty JSON list of token ids")
    if any(type(i) is not int for i in ids):
        raise ValueError(f"draft_vocab_file {path!r} must hold integers only")
    if len(set(ids)) != len(ids):
        raise ValueError(f"draft_vocab_file {path!r} holds duplicate ids")
    limit = min(vocab_size, _MAX_EXACT_ID)
    if min(ids) < 0 or max(ids) >= limit:
        raise ValueError(f"draft_vocab_file {path!r} ids must lie in [0, {limit}) "
                         f"(vocab {vocab_size}, ids are exact in float32 below {_MAX_EXACT_ID})")
    return ids


def build(lm_head, path: str) -> ReducedVocabDraftHead:
    """Validate ``path`` against a plain vocab-sharded bf16/fp16 ``lm_head`` and build the head; raises
    ValueError (never silently ignores the option) when either does not fit."""
    from .vocab_parallel import is_vocab_sharded_lm_head
    if not is_vocab_sharded_lm_head(lm_head):
        raise ValueError(
            f"draft_vocab_file needs a plain vocab-sharded LM head, found {type(lm_head).__name__}")
    if lm_head.weight.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"draft_vocab_file needs a bf16/fp16 LM head, found {lm_head.weight.dtype}")
    ids = load_ids(path, lm_head.out_features * lm_head.tp_size)
    return ReducedVocabDraftHead(lm_head, ids)
