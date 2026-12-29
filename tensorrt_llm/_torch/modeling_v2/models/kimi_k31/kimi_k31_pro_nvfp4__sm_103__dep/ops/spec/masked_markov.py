# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ancestral full-vocabulary DSpark samples and exact FP32 proposals for DEP24."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.speculative.vocab_parallel import markov_sampled_chain

from ...kernels.spec.masked_markov import masked_markov_chain


class Dep24MaskedMarkov(OpWrapper):
    """Write `probs[slots]` and return sampled tokens, with zero base logits at the dummy slot."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="unfiltered k5 block, permuted live slots", spec=dict(rows=23, padded=False)),
        Cell(why="wide k5 block with a dummy request", spec=dict(rows=32, padded=True)),
    )

    def __call__(
        self, logits, anchors, w1, w2, temperatures, seeds, offsets, probs, slots, dummy_slot
    ):
        return masked_markov_chain(
            logits, anchors, w1, w2, temperatures, seeds, offsets, probs, slots, dummy_slot
        )

    def reference(
        self, logits, anchors, w1, w2, temperatures, seeds, offsets, probs, slots, dummy_slot
    ):
        masked = logits.masked_fill((slots == dummy_slot)[:, None, None], 0)
        return markov_sampled_chain(
            masked, anchors, w1, w2, temperatures, seeds, offsets, probs, slots
        )

    def is_valid(
        self, logits, anchors, w1, w2, temperatures, seeds, offsets, probs, slots, dummy_slot
    ):
        batch, steps, vocab = logits.shape
        device = logits.device
        assert logits.is_cuda and logits.dtype == torch.float32 and logits.stride(-1) == 1
        assert (
            0 < vocab < 2**24
            and w1.shape == w2.shape
            and w1.shape[0] == vocab
            and w1.is_contiguous()
        )
        assert probs.dtype == torch.float32 and probs.stride(-1) == 1
        assert probs.ndim == 3 and probs.shape[1] >= steps and probs.shape[2] >= vocab
        assert offsets.shape == (steps, batch) and (batch <= 1 or offsets.stride(1) == 1)
        assert all(
            t.shape == (batch,) and (batch <= 1 or t.stride(0) == 1)
            for t in (slots, temperatures, anchors, seeds)
        )
        assert all(
            t.device == device
            for t in (anchors, w1, w2, temperatures, seeds, offsets, probs, slots)
        )
        assert slots.dtype in (torch.int32, torch.int64)
        assert isinstance(dummy_slot, int) and 0 <= dummy_slot < probs.shape[0]
        if batch > 0 and not torch.cuda.is_current_stream_capturing():
            assert int(slots.min().item()) >= 0 and int(slots.max().item()) < probs.shape[0]


dep24_masked_markov = Dep24MaskedMarkov()
