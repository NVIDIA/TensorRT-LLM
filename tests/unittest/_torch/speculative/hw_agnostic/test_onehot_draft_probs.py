# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-hot draft-probability rows for requests whose draft distribution this step did not produce.

* ``write_padding_onehot_draft_probs`` / ``write_context_onehot_draft_probs`` equal an advanced-index write and, with
  the ``context_onehot_index_fill`` opt-in, issue no host sync.
"""

import types

import pytest
import torch

from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpecWorkerBase

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@needs_cuda
@pytest.mark.parametrize("padding_fills", [False, True])
def test_onehot_writes_match_an_indexed_write_without_sync(padding_fills):
    """Padding rows (a slot may repeat) and context rows (ahead of generation rows, up to the generation vocab), also
    with the padding rows written by basic-indexed fills (padding_onehot_fills)."""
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
        padding_onehot_fills=padding_fills,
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
