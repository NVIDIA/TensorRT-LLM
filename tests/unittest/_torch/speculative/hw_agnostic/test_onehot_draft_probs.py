# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-hot draft-probability rows for requests whose draft distribution this step did not produce.

* ``write_padding_onehot_draft_probs`` / ``write_context_onehot_draft_probs`` equal an advanced-index write and, with
  the ``context_onehot_index_fill`` opt-in, issue no host sync.
* A mixed step's context rows span the published (full-vocab) width, not a vocab-sharded drafter's shard.
* A disaggregated generation request verifies dummy tokens against the one-hot row under rejection sampling.
"""

import types

import pytest
import torch

from tensorrt_llm._torch.speculative.dflash import _context_onehot_vocab
from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpecWorkerBase
from tensorrt_llm._torch.speculative.utils import disagg_gen_first_draft_tokens

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@needs_cuda
def test_onehot_writes_match_an_indexed_write_without_sync():
    """Padding rows (a slot may repeat) and context rows (ahead of generation rows, up to the generation vocab)."""
    torch.manual_seed(0)
    num_slots, draft_len, vocab, gen_vocab = 9, 4, 96, 64
    draft_probs = torch.rand((num_slots, draft_len + 1, vocab), device="cuda")
    slot_ids = torch.tensor([5, 1, 7, 2, 0], dtype=torch.long, device="cuda")
    metadata = types.SimpleNamespace(
        use_rejection_sampling=True,
        draft_probs=draft_probs.clone(),
        batch_slot_ids=slot_ids,
        draft_probs_vocab_size=vocab,
        draft_probs_last_dim=gen_vocab,
        # The last row is the shared scratch row; every padding slot sits below it.
        dummy_slot_row=num_slots - 1,
        num_seq_slots=num_slots - 1,
        max_num_requests=num_slots - 1,
        is_cuda_graph=False,
        context_onehot_index_fill=True,
    )
    padding = [6, 3, 6]
    expected = draft_probs.clone()
    for rows in (torch.tensor(padding, device="cuda"), slot_ids[:2]):
        expected[rows, :draft_len, :gen_vocab] = 0.0
        expected[rows, :draft_len, 0] = 1.0
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        SpecMetadata.write_padding_onehot_draft_probs(metadata, padding, draft_len)
        metadata.draft_probs_last_dim = None
        SpecWorkerBase.write_context_onehot_draft_probs(None, metadata, 2, 3, draft_len, gen_vocab)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert torch.equal(metadata.draft_probs, expected)


SHARD, FULL, K, SLOTS = 4, 8, 3, 4


def _stale_metadata(published):
    # Every slot row holds a stale distribution; one context request (slot 2), then one generation request (slot 0).
    return types.SimpleNamespace(
        use_rejection_sampling=True,
        draft_probs=torch.full((SLOTS, K, FULL), 0.5),
        batch_slot_ids=torch.tensor([2, 0]),
        draft_probs_last_dim=published,
        draft_probs_vocab_size=FULL,
        dummy_slot_row=SLOTS - 1,
        num_seq_slots=SLOTS - 1,
        max_num_requests=SLOTS - 1,
        is_cuda_graph=False,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "published, num_gens, expected", [(FULL, 1, FULL), (0, 1, SHARD), (FULL, 0, None)]
)
def test_context_onehot_width(published, num_gens, expected):
    """The published width; the logits' before any scatter; no generation request leaves it to the writer."""
    md = _stale_metadata(published)
    assert _context_onehot_vocab(md, num_gens=num_gens, draft_logits_vocab=SHARD) == expected


REJ = types.SimpleNamespace(use_rejection_sampling=True)
STRICT = types.SimpleNamespace(use_rejection_sampling=False)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "ctx_drafts, policy, spec, expected",
    [
        ([5, 6, 7], REJ, True, ([0] * K, True)),
        ([5], STRICT, True, ([5, 0, 0], False)),
        (None, REJ, False, ([], False)),
    ],
)
def test_disagg_gen_first_draft_tokens(ctx_drafts, policy, spec, expected):
    assert disagg_gen_first_draft_tokens(ctx_drafts, policy, spec, K) == expected
