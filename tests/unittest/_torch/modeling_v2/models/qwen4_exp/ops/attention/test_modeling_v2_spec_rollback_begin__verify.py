# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the `spec_rollback_begin__verify` entry: every certified cell bitwise against its
composed torch `reference`, eagerly and in a capture replayed at new slots."""

from __future__ import annotations

import itertools

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_rollback_planes import (  # noqa: E501
    plane_table as _plane_table,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.spec_rollback_begin__verify import (  # noqa: E501
    spec_rollback_begin,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "the rollback handler test requires a CUDA device"

DEV = "cuda"
EOS, VOCAB, NGRAM = 248044, 248320, 3
KERNEL, DILATION, CHANNELS = 4, 3, 64
STATE_LEN = (KERNEL - 1) * DILATION
TPB, INDEX_DIM, LAYERS, COMPRESS = 32, 128, 3, 4
SLOTS, PAGES, BLOCKS_PER_SEQ = 24, 48, 4


class _Batch:
    """One verify step: fresh context requests of `ctx_lens` rows, then generation requests of
    `p` rows at `gen_starts` cached tokens, in `slots`. Generation request `s` reuses request
    `dup_of[s]`'s block-table row, as the CUDA-graph padding dummy does."""

    def __init__(self, seed, ctx_lens, gen_starts, p, slots, dup_of=None):
        g = torch.Generator().manual_seed(seed)
        self.ctx_lens, self.num_contexts, self.p = list(ctx_lens), len(ctx_lens), p
        self.n = len(gen_starts)
        self.slots = torch.tensor(slots, dtype=torch.int32, device=DEV)
        assert self.slots.shape[0] == self.num_contexts + self.n
        lengths = self.ctx_lens + [p] * self.n
        starts = [0] * self.num_contexts + list(gen_starts)
        perm = torch.randperm(PAGES, generator=g)
        table = torch.reshape(perm[: len(lengths) * BLOCKS_PER_SEQ], [len(lengths), -1])
        for dup, original in (dup_of or {}).items():
            table[self.num_contexts + dup] = table[self.num_contexts + original]
        self.block_table = table.to(DEV, torch.int32)
        req, logical = [], []
        for r, (length, start) in enumerate(zip(lengths, starts)):
            req += [r] * length
            logical += range(start, start + length)
        self.rows = len(req)
        self.prefix = sum(self.ctx_lens)
        self.req_idx = torch.tensor(req, dtype=torch.int32, device=DEV)
        self.logical = torch.tensor(logical, dtype=torch.int64, device=DEV)
        self.carry = torch.tensor(_carried(self), dtype=torch.bool, device=DEV)
        self.lengths = lengths
        self.qsl = _qsl(lengths)

        # Every pre-step pool and plane is random, so a stray write shows.
        self.ngram0 = torch.randint(0, VOCAB, (SLOTS, NGRAM - 1), generator=g).to(DEV)
        self.conv0 = torch.randn(SLOTS, CHANNELS, STATE_LEN, generator=g).to(DEV, torch.bfloat16)
        self.index0 = [
            torch.randn(PAGES, TPB, 1, INDEX_DIM, generator=g).to(DEV, torch.bfloat16)
            for _ in range(LAYERS)
        ]
        self.position0 = torch.randint(0, 1 << 20, (PAGES, TPB, 3), generator=g).to(
            DEV, torch.int32
        )
        self.ids = torch.randint(0, VOCAB, (self.rows,), generator=g).to(DEV, torch.int32)
        self.x = torch.randn(self.rows, CHANNELS, generator=g).to(DEV, torch.bfloat16)
        self.keys = [
            torch.randn(self.rows, 1, INDEX_DIM, generator=g).to(DEV, torch.bfloat16)
            for _ in range(LAYERS)
        ]
        self.anchor_keys = [
            torch.randn(self.rows, 1, INDEX_DIM, generator=g).to(DEV, torch.bfloat16)
            for _ in range(LAYERS)
        ]
        self.coords = torch.randint(0, 1 << 20, (self.rows, 3), generator=g).to(DEV, torch.int32)
        self.ngram, self.conv = self.ngram0.clone(), self.conv0.clone()
        self.index, self.position = [t.clone() for t in self.index0], self.position0.clone()
        self.accepted = torch.ones(self.num_contexts + self.n, dtype=torch.int32, device=DEV)

    def reset(self):
        self.ngram.copy_(self.ngram0)
        self.conv.copy_(self.conv0)
        for live, pre in zip(self.index, self.index0):
            live.copy_(pre)
        self.position.copy_(self.position0)

    def set_accepted(self, gen_accepted):
        assert len(gen_accepted) == self.n
        assert all(1 <= a <= self.p for a in gen_accepted)
        self.gen_accepted = list(gen_accepted)
        values = [1] * self.num_contexts + list(gen_accepted)
        self.accepted.copy_(torch.tensor(values, dtype=torch.int32))


def _qsl(lengths):
    return torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int64, device=DEV)


def _carried(b):
    """Per sequence, whether it carries a state (generation) or starts fresh (context)."""
    return [False] * b.num_contexts + [True] * b.n


def _bits(t):
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


def _slots(num):
    return list(range(3, 3 + 2 * num, 2))


@pytest.mark.parametrize(
    "cell", spec_rollback_begin.CELLS, ids=[c.why[:40] for c in spec_rollback_begin.CELLS]
)
def test_certified_cells(cell, certifying):  # noqa: F811 — fixture by name
    """Bitwise the composed torch reference, eagerly and in a capture replayed at new slots."""
    certifying(spec_rollback_begin)
    n, p = cell.spec["requests"], cell.spec["p"]
    starts = [(37 * s + 5) % 100 for s in range(n)]
    b = _Batch(23 + n * p, (), starts, p, _slots(n))
    planes = [torch.randn_like(b.index0[i % LAYERS]) for i in range(cell.spec["planes"])]
    ptrs, strides = _plane_table(planes)
    args = (b.req_idx, b.logical, b.block_table, TPB)
    got = spec_rollback_begin(*args, ptrs, strides, b.position0)
    want = spec_rollback_begin.reference(*args, planes, b.position0)
    for g, w in zip(got, want):
        assert torch.equal(_bits(g), _bits(w))
    if not cell.spec["capture"]:
        return
    logical = b.logical.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = spec_rollback_begin(
            b.req_idx, logical, b.block_table, TPB, ptrs, strides, b.position0
        )
    logical.add_(3)
    graph.replay()
    torch.cuda.synchronize()
    want = spec_rollback_begin.reference(
        b.req_idx, logical, b.block_table, TPB, planes, b.position0
    )
    for g, w in zip(outs, want):
        assert torch.equal(_bits(g), _bits(w)), "replay at new slots"
