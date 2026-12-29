# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused DSpark Markov correction must reproduce the unfused chain bit for bit."""

import dataclasses

import pytest
import torch

from tensorrt_llm._torch.models.modeling_speculative import VanillaMarkov
from tensorrt_llm._torch.speculative.dspark_markov_logits import (
    prepare_markov_table,
    try_markov_logits,
)

# Not a multiple of the 256-column tile: the last tile is partial.
VOCAB, RANK, BLOCK = 4099, 256, 5


def _inputs(batch: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 base logits with NaN, ties, signed zeros and all -inf rows; anchors with invalid IDs.

    An invalid anchor adds the zero embedding's bias, so the first row's ties carry over.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn(batch, BLOCK, VOCAB, generator=gen, device="cuda") * 3
    for b in range(batch):
        for k in range(BLOCK):
            row, mode = base[b, k], (seed + 3 * b + k) % 5
            if mode == 1:
                row[(seed * 31 + b) % VOCAB] = row[(seed * 57 + b + 3) % VOCAB] = float("nan")
            elif mode == 2:
                row[VOCAB - 1] = row[7] = row.max() + 64
            elif mode == 3:
                row.clamp_(max=0.0)
                row[(seed * 13 + b) % VOCAB] = -0.0
            elif mode == 4 and k == 2:
                row.fill_(-float("inf"))
    anchor = torch.randint(0, VOCAB, (batch,), generator=gen, device="cuda")
    anchor[0] = (-1, VOCAB + 5, 2**33, int(anchor[0]))[seed % 4]
    return base.bfloat16(), anchor


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({4: torch.int32, 2: torch.int16}[t.element_size()])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize(
    "batch,use_table,merged",
    [(1, False, False), (1, True, False), (1, True, True), (3, True, False)],
)
@torch.inference_mode()
def test_markov_logits_match_unfused_chain(
    batch: int, use_table: bool, merged: bool, dtype
) -> None:
    """Graph replays with changing inputs; the table serves batch one, other batches run live.

    ``merged`` runs the SM103 chain of an FP32 table on any GPU. Its integer order of the FP32
    maxima must break NaN, signed-zero and cross-tile ties as the unfused chain does.
    """
    if merged and dtype != torch.float32:
        pytest.skip("the merged chain reads an FP32 table")
    torch.manual_seed(0)
    with torch.device("cuda"):
        head = VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK).to(dtype)
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    table = prepare_markov_table(w1, w2) if use_table else None
    if use_table:
        assert table is not None and table.bias.shape == (VOCAB + 1, VOCAB)
        table = dataclasses.replace(table, merged=merged)
    base, anchor = _inputs(batch, 1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert try_markov_logits(base, anchor, w1, w2, table=table) is not None
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens, corrected = try_markov_logits(base, anchor, w1, w2, table=table)
    assert corrected.dtype == torch.promote_types(base.dtype, dtype)

    def check(seed: int) -> None:
        graph.replay()
        want_tokens, want = head.sample_block_tokens(
            base, first_prev_token_ids=anchor, hidden_states=None
        )
        assert torch.equal(_bits(corrected), _bits(want)), seed
        assert torch.equal(tokens, want_tokens), seed

    for seed in range(2, 10):
        new_base, new_anchor = _inputs(batch, seed)
        base.copy_(new_base)
        anchor.copy_(new_anchor)
        check(seed)
    if use_table:
        # A reload rebuilds the same storage, which the captured graph keeps reading.
        w2.mul_(-0.5)
        assert prepare_markov_table(w1, w2, table) is table
        check(-1)
