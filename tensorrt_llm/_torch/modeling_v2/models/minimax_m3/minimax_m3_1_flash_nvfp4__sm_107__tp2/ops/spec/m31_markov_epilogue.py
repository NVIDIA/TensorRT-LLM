# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""S4FE (the Markov chain epilogue fold): the in-tree DSpark Markov chain of a draft block (full vocab, replicated on
both ranks) with its elementwise tail fused per position.

The in-tree chain (models/modeling_speculative.py dspark_markov_chain, cast_bias_to_logits, the unsharded argmax of
interface.py greedy_sample_draft_with_tp_gather) runs per position k: bias = F.linear(markov_prev_embeddings(prev, w1),
w2) (bf16), then bias.to(fp32), base[:, k] + bias, argmax, and finally torch.cat of the corrected rows. Here the same
embedding (position 0: ``mv2_minimax_m3::minimax_m31_markov_prev_embed``, one gather) and the same F.linear run;
``mv2_minimax_m3::minimax_m31_markov_epilogue`` does the rest in one pass: the fp32 add (one add.rn, as torch's), the
corrected row written in place of the cat, torch's argmax order (NaN wins, ties take the lower index) and the next
position's embedding w1[prev] (prev is in vocab, so the mask is a no-op). Bitwise the in-tree corrected logits by
construction.

The fused pass is the epilogue kernel with its two helper launches (the position-0 gather and the bias GEMM whose output
it reads). Blocks wider than the workspace (``MAX_ROWS`` requests) or outside the kernel's layout take the engine's
in-tree chain (``vocab_parallel.markov_chain_logits``, what the worker's base class runs), chosen here by shape.

Workspace: a partials buffer (rows x splits x 8 B) and rows int32 counters that every launch leaves zero, allocated by
the caller outside capture (``workspace``) and passed in.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.models.modeling_speculative import (
    dspark_markov_chain,
    dspark_markov_step_bias,
    markov_prev_embeddings,
)
from tensorrt_llm._torch.speculative.vocab_parallel import markov_chain_logits


def _markov_chain_logits(base_logits, first_prev_tokens, markov_w1, markov_w2, argmax_fn=None):
    """The in-tree chain's corrected logits over raw Markov tensors: ``dspark_markov_chain`` with the bias
    ``dspark_markov_step_bias(prev, w1, w2)`` cast to the logits' dtype (the DFlash drafter's form)."""

    def step_bias(prev_tokens, step_hidden):
        del step_hidden
        return dspark_markov_step_bias(prev_tokens, markov_w1, markov_w2)

    _, corrected = dspark_markov_chain(
        base_logits,
        first_prev_tokens,
        step_bias,
        next_token_fn=argmax_fn,
        cast_bias_to_logits=True,
    )
    return corrected


# Request capacity covers 448 verify rows at K3 (112 requests).
MAX_ROWS = 112  # capacity: fixed
# Splits per row are at most d / 4 / 1024 (markovEpilogueSplits); the workspace holds the 200064-vocab maximum.
MAX_SPLITS = 1024  # capacity: fixed


def workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The epilogue's (partials, counters) on ``device``; allocate outside CUDA-graph capture."""
    return (
        torch.empty(MAX_ROWS * MAX_SPLITS * 8, dtype=torch.uint8, device=device),
        torch.zeros(MAX_ROWS, dtype=torch.int32, device=device),
    )


@functools.lru_cache(maxsize=None)
def _splits(rows: int, d: int) -> int:
    return int(family_ops().minimax_m31_markov_epilogue_splits(rows, d))


def _prev_embeddings(first_prev: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
    """Position 0's embedding: TAIL_BK3 (B) ``minimax_m31_markov_prev_embed`` (one gather, bitwise the in-tree masked
    embedding) for its layout (1-D ids, a contiguous bf16 ``w1``), else the in-tree ``markov_prev_embeddings``."""
    prev = first_prev.long()
    if prev.dim() == 1 and w1.dim() == 2 and w1.dtype == torch.bfloat16 and w1.is_contiguous():
        return family_ops().minimax_m31_markov_prev_embed(prev.contiguous(), w1)
    return markov_prev_embeddings(prev, w1)


def _fused_layout(base, w1, w2) -> bool:
    """The epilogue kernel's layout and capacity: fp32 contiguous [B, K, d], 1 <= B <= MAX_ROWS, d % 4 == 0, bf16
    weights with a contiguous ``w1`` of at least d rows and a ``w2`` of exactly d rows."""
    return (
        base.dim() == 3
        and base.dtype == torch.float32
        and base.is_contiguous()
        and 1 <= base.shape[0] <= MAX_ROWS
        and base.shape[2] % 4 == 0
        and w1.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and w1.is_contiguous()
        and w2.shape[0] == base.shape[2]
        and w1.shape[0] >= base.shape[2]
    )


class M31MarkovChainFused(OpWrapper):
    """The in-tree Markov chain's corrected logits [B, K, d] (full vocab) of a draft block: the fused tail for blocks
    of up to ``MAX_ROWS`` requests in the kernel's layout, else the engine's in-tree chain."""

    ARCHS = frozenset({Arch.SM_107})

    # Every block this ModelCore drafts: 1 .. MAX_ROWS requests at K3, 1 .. 64 at K7 (the served draft length, up to the
    # accuracy harness's batch of 64). Wider blocks take the engine's own chain (not this op's to certify).
    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=f"{b} requests at K{k}", spec=dict(b=b, k=k, d=200064))
        for k, rows in ((3, range(1, MAX_ROWS + 1)), (7, range(1, 65)))
        for b in rows
    )

    note = """
    The F.linear and the position-0 embedding are the in-tree calls themselves, so cuBLAS picks the same tactic; the
    kernel's add, argmax order and embedding copy are exact, so the corrected logits are the in-tree bits.
    """

    def __call__(
        self,
        base: torch.Tensor,
        first_prev: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        partials: torch.Tensor,
        counters: torch.Tensor,
    ) -> torch.Tensor:
        if not _fused_layout(base, w1, w2):
            return markov_chain_logits(base, first_prev, w1, w2)
        rows, block, d = base.shape
        splits = _splits(rows, d)
        out = torch.empty_like(base)
        prev = torch.empty(rows, dtype=torch.int64, device=base.device)
        emb = _prev_embeddings(first_prev, w1)
        epilogue = family_ops().minimax_m31_markov_epilogue
        for k in range(block):
            bias = F.linear(emb, w2)
            nxt = torch.empty_like(emb) if k + 1 < block else None
            epilogue(base, k, bias, out, prev, w1, nxt, partials, counters, splits)
            emb = nxt
        return out

    def reference(self, base, first_prev, w1, w2, partials=None, counters=None) -> torch.Tensor:
        """The in-tree chain with the unsharded argmax (interface.py greedy_sample_draft_with_tp_gather)."""
        return _markov_chain_logits(
            base, first_prev, w1, w2,
            argmax_fn=lambda x: torch.argmax(x, dim=-1).type(torch.int32).long(),
        )  # fmt: skip

    def is_valid(self, base, first_prev, w1, w2, partials, counters) -> None:
        assert base.dtype == torch.float32 and base.dim() == 3, "base: fp32 [B, K, d]"
        # Counters must start at zero (every launch leaves them zero); a stale counter changes the reduction.
        assert counters.numel() >= MAX_ROWS and partials.numel() >= MAX_ROWS * MAX_SPLITS * 8


m31_markov_chain_fused = M31MarkovChainFused()
