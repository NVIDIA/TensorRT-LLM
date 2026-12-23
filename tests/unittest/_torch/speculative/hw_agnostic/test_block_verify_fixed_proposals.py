# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Block verification with fixed proposals (``draft_prob_lens``) and a block verify override.

The override gets the slot store, the rows' slots and the fixed-proposal lengths (no gathered copy, no one-hot), or no
lengths when there are no fixed proposals (real acceptance: ``draft_prob_lens`` is None). If it declines, it gets the
gathered rows with the one-hot applied, as the stock path builds them. Either way the step's accepted tokens and counts
are the stock path's.
"""

import types

import pytest
import torch

from tensorrt_llm._torch.speculative import block_verification as stock_bv
from tensorrt_llm._torch.speculative import interface as interface_ops
from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpecWorkerBase

pytestmark = pytest.mark.cpu_only

_VOCAB = 8
_DRAFTS = 3


class _StubSpecWorker(SpecWorkerBase):
    @property
    def max_draft_len(self) -> int:
        return _DRAFTS

    def _forward_impl(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError


def _worker() -> _StubSpecWorker:
    worker = _StubSpecWorker.__new__(_StubSpecWorker)
    torch.nn.Module.__init__(worker)
    worker.force_num_accepted_tokens = 0.0
    worker._d2t = None
    worker._compute_probs_from_logits = lambda mode, scores, *params: scores.softmax(-1)
    seed = torch.tensor([11, 12], dtype=torch.int64)
    offset = torch.tensor([5, 9], dtype=torch.int64)
    worker._rng_state_per_request = lambda *args, slot: (seed, offset)
    # The emitted draw: the largest weight (the stock sampler is a CUDA kernel).
    worker._sample_from_logits = lambda mode, logits, *args, seed, offset: logits.argmax(-1)
    worker._unfiltered_sampling_params = lambda mode, like: ()
    return worker


def _step(prob_lens):
    g = torch.Generator().manual_seed(3)
    store = torch.rand(3, _DRAFTS, _VOCAB, generator=g)
    store /= store.sum(-1, keepdim=True)
    # Stored rows past a fixed position are never valid proposals here.
    store[2, 1:] = float("nan")
    spec = SpecMetadata(
        max_num_requests=2,
        max_draft_len=_DRAFTS,
        max_total_draft_tokens=_DRAFTS,
        runtime_draft_len=_DRAFTS,
        draft_tokens=torch.tensor([[5, 1, 6], [2, 7, 0]], dtype=torch.int32),
        batch_slot_ids=torch.tensor([2, 0]),
        use_rejection_sampling=True,
        is_all_greedy_sample=False,
        draft_prob_lens=prob_lens,
        draft_probs=store,
        draft_probs_vocab_size=_VOCAB,
        draft_probs_last_dim=_VOCAB,
        temperatures=torch.ones(8),
        top_ks=torch.full((8,), _VOCAB, dtype=torch.int32),
        top_ps=torch.ones(8),
        min_ps=torch.zeros(8),
    )
    spec.rejection_sample_method = "block"
    logits = torch.randn(2 * (_DRAFTS + 1), _VOCAB, generator=g) * 2
    # Make the drafted tokens likely, so the accepted lengths are not all zero.
    for r, row in enumerate(spec.draft_tokens.tolist()):
        for j, token in enumerate(row):
            logits[r * (_DRAFTS + 1) + j, token] += 4
    attn = types.SimpleNamespace(num_contexts=0, num_seqs=2)
    return spec, logits, attn, store


def _reference_override(calls, declines):
    """An override that computes the stock verification from what it is handed (or declines), recording its calls."""

    def verify(draft, slot_ids, draft_tokens, target_probs, seed, offset, sample_emitted, **kwargs):
        calls.append((draft, slot_ids, kwargs))
        if declines:
            return None
        rows = (
            draft
            if slot_ids is None
            else draft[slot_ids, : draft_tokens.shape[1], : target_probs.shape[-1]]
        )
        if kwargs.get("prob_lens") is not None:
            rows = interface_ops._fixed_proposals(rows, draft_tokens, kwargs["prob_lens"])
        return stock_bv.block_verify(
            draft_tokens,
            rows,
            target_probs,
            stock_bv.counter_uniforms(seed, offset, draft_tokens.shape[1]),
            sample_emitted=sample_emitted,
        )

    return verify


def _lens(prob_lens):
    return None if prob_lens is None else torch.tensor(prob_lens, dtype=torch.int32)


@pytest.mark.parametrize("prob_lens", [[1, 3], [3, 3], [0, 2], None])
@pytest.mark.parametrize("declines", [False, True])
def test_the_override_reads_fixed_proposals_in_place_or_gets_them_gathered(prob_lens, declines):
    spec, logits, attn, store = _step(_lens(prob_lens))
    before = store.clone()
    want = _worker().sample_and_accept_draft_tokens(logits, attn, spec)

    spec, logits, attn, store = _step(_lens(prob_lens))
    worker = _worker()
    calls = []
    assert worker.enable_block_verify_override(_reference_override(calls, declines))
    got = worker.sample_and_accept_draft_tokens(logits, attn, spec)

    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    assert torch.equal(store.nan_to_num(), before.nan_to_num())
    gathered = before[[2, 0]]
    if prob_lens is not None:
        gathered = interface_ops._fixed_proposals(gathered, spec.draft_tokens, _lens(prob_lens))
    draft, slot_ids, kwargs = calls[0]
    assert draft is store and slot_ids.tolist() == [2, 0]
    # No fixed proposals (real acceptance): the rows are still read in place, and no lengths are passed.
    lens = kwargs.get("prob_lens")
    assert (None if lens is None else lens.tolist()) == prob_lens
    if declines:
        # The gathered rows, fixed proposals one-hot, once the in-place call declined.
        draft, slot_ids, kwargs = calls[-1]
        assert slot_ids is None and not kwargs
        assert torch.equal(draft.nan_to_num(), gathered.nan_to_num())
    assert len(calls) == (2 if declines else 1)


def test_an_override_reads_rows_in_place_only_for_block_verification():
    worker = _worker()
    spec = types.SimpleNamespace(rejection_sample_method="block")
    assert not worker._block_verify_reads_slots(spec)
    worker.enable_block_verify_override(lambda *args, **kwargs: None)
    assert worker._block_verify_reads_slots(spec)
    assert not worker._block_verify_reads_slots(
        types.SimpleNamespace(rejection_sample_method="standard")
    )
    worker.enable_block_verify_override(None)
    assert not worker._block_verify_reads_slots(spec)
