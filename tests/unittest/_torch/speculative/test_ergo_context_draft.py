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
"""Verify the final prompt block, proposal slots and draft page limits on CPU."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.speculative.dflash import ContextDraft
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.ergo_context_draft import _has_block_space, draft_first_block
from tensorrt_llm._torch.speculative.interface import _RNG_SLOT_SPAN
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

pytestmark = pytest.mark.cpu_only


def _context(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    worker = object.__new__(DSparkWorker)
    torch.nn.Module.__init__(worker)
    worker._ergo_draft = True
    worker.mapping = None
    worker.guided_decoder = worker._d2t = worker._vocab_parallel = None
    worker.spec_config = SimpleNamespace(use_ancestral_draft_sampling=True)
    worker._dummy_slot = 3
    worker._compute_block_size = 8
    worker._resolved_mask_token_id = 15
    worker._ctx_buf_inited = worker._ctx_paged = worker._ctx_unified_cache = True
    worker._ctx_kv_manager = SimpleNamespace(_shared_draft_block_width=8)
    # Batch row zero maps to context slot two and proposal slot one.
    worker._req_to_slot = {45: 2}
    worker._batch_to_slot_buffer = SimpleNamespace(tensor=torch.tensor([2]))
    worker._ctx_len_host = [0, 0, 98, 0]
    worker._ctx_len = torch.tensor(worker._ctx_len_host)
    worker._max_ctx = 120
    worker._ctx_page_size = 32
    worker._ctx_base_pages = torch.tensor([0, 0, 2, 0])
    worker._ctx_block_counts = torch.tensor([4])
    worker._ctx_block_tables = torch.tensor([[13, 21, 34, 55]], dtype=torch.int32)
    worker._ctx_block_tables_read = torch.zeros_like(worker._ctx_block_tables)
    worker._ctx_k_buf = worker._ctx_v_buf = None
    worker._ctx_kv_buf = object()
    attention = SimpleNamespace(num_contexts=1, num_seqs=1, num_ctx_tokens=12)
    meta = SimpleNamespace(
        context_draft=ContextDraft(45, 1, stored=True),
        request_ids=[45],
        batch_slot_ids=torch.tensor([1]),
        dummy_slot_row=3,
        runtime_draft_len=8,
        use_rejection_sampling=True,
        is_cuda_graph=False,
        is_ragged_verify=False,
        wants_advanced_draft_sampling=True,
        is_all_greedy_sample=False,
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
        vocab_size=16,
        draft_probs=torch.full((4, 8, 16), -1.0),
        draft_probs_last_dim=0,
        request_seeds=torch.tensor([237]),
        request_offsets=torch.tensor([501]),
        rng_draft_slot=lambda k: 9 + k,
        request_temperatures=torch.ones(1),
        request_top_ks=torch.zeros(1, dtype=torch.int32),
        request_top_ps=torch.ones(1),
        request_min_ps=torch.zeros(1),
    )
    accepted = torch.full((1, 9), -1, dtype=torch.int32)
    accepted[0, 0] = 11
    hidden = torch.eye(16)[:8]
    trained = torch.full((16,), -2.0)
    head = torch.nn.Identity()

    def forward(**inputs):
        torch.testing.assert_close(inputs["noise_embedding"][0, 0], torch.eye(16)[11])
        torch.testing.assert_close(inputs["noise_embedding"][0, 1:], trained.expand(7, -1))
        assert inputs["ctx_kv_cache"] is worker._ctx_kv_buf
        assert inputs["query_positions"].tolist() == [list(range(98, 106))]
        assert inputs["num_ctx_per_req"].tolist() == [34]
        assert inputs["ctx_page_table"].tolist() == [[34, 55, 55, 55]]
        assert inputs["ctx_cache_batch_idx"].tolist() == [0]
        return hidden

    def logits(states, lm_head, metadata, all_rows):
        assert metadata is attention and lm_head is head and all_rows
        torch.testing.assert_close(states, hidden)
        return lm_head(states)

    model = SimpleNamespace(
        project_target_hidden=torch.nn.Identity(),
        shift_label=True,
        has_markov_head=True,
        markov_w1=torch.eye(16),
        markov_w2=torch.eye(16).roll(1, 0),
        mask_token_id=15,
        mask_token_embedding=trained,
        draft_model_full=SimpleNamespace(
            model=SimpleNamespace(embed_tokens=torch.nn.Embedding.from_pretrained(torch.eye(16)))
        ),
        dflash_forward=forward,
        draft_lm_head=head,
        lm_head=None,
        logits_processor=logits,
        apply_draft_logit_transform=lambda x: 2 * x,
    )
    return worker, model, attention, meta, accepted


def test_first_block_stores_the_proposal_for_each_predecessor(monkeypatch):
    worker, model, attention, meta, accepted = _context(monkeypatch)
    draws = []

    def draw(mode, logits, *params, seed, offset):
        assert mode == AdvancedSamplingMode.FULL
        assert seed.tolist() == [237]
        draws.append(offset.item())
        q = logits.softmax(-1)
        chosen = torch.multinomial(q, 1, generator=torch.Generator().manual_seed(offset.item()))
        return chosen.flatten().int(), q

    worker._sample_from_logits_with_probs = draw
    result = draft_first_block(worker, model, attention, meta, accepted)
    assert result is not None
    assert result.shape == (1, 8) and result.dtype == torch.int32
    assert draws == [501 + i * _RNG_SLOT_SPAN for i in range(9, 17)]
    previous = torch.cat((accepted[0, :1], result[0, :7]))
    expected = (2 * torch.eye(16)[:8] + F.one_hot((previous.long() + 1) % 16, 16)).softmax(-1)
    torch.testing.assert_close(meta.draft_probs[1], expected)
    assert meta.draft_probs_last_dim == 16
    assert (meta.draft_probs[[0, 2, 3]] == -1).all()
    assert worker._ctx_len.tolist() == worker._ctx_len_host
    assert worker._ctx_block_tables.tolist() == [[13, 21, 34, 55]]


def test_first_block_argmax_replaces_only_its_slot(monkeypatch):
    worker, model, attention, meta, accepted = _context(monkeypatch)
    meta.wants_advanced_draft_sampling = False
    meta.is_all_greedy_sample = True

    def draft(draft_model, block, inputs):
        assert draft_model is model and inputs["first_prev_tokens"].tolist() == [11]
        return block.argmax(-1)

    worker._vocab_parallel = SimpleNamespace(
        head=SimpleNamespace(local_logits=torch.nn.Identity()), draft_tokens=draft
    )
    result = draft_first_block(worker, model, attention, meta, accepted)
    assert result is not None
    assert result.tolist() == [list(range(8))]
    assert meta.draft_probs_last_dim == 16
    torch.testing.assert_close(meta.draft_probs[1], torch.eye(16)[:8])
    assert (meta.draft_probs[[0, 2, 3]] == -1).all()


def test_first_block_falls_back_without_touching_proposals(monkeypatch):
    worker, model, attention, meta, accepted = _context(monkeypatch)
    for obj, field, bad in (
        (worker, "guided_decoder", object()),
        (model, "project_target_hidden", None),
        (model, "shift_label", False),
        (worker, "_resolved_mask_token_id", None),
        (worker, "_ctx_block_tables", None),
        (attention, "num_seqs", 2),
        (meta, "is_cuda_graph", True),
        (meta, "request_ids", [46]),
        (meta, "runtime_draft_len", 7),
        (meta, "request_offsets", None),
        (meta, "batch_slot_ids", None),
        (meta, "context_draft", None),
        (meta.context_draft, "stored", False),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, field, bad)
            assert draft_first_block(worker, model, attention, meta, accepted) is None
    assert (meta.draft_probs == -1).all()
    assert not worker._ctx_block_tables_read.any()


def test_first_block_uses_only_guaranteed_pages(monkeypatch):
    worker, *_ = _context(monkeypatch)
    manager = worker._ctx_kv_manager
    manager._kv_alloc_extra_tokens = 7
    cache = SimpleNamespace(capacity=200)
    manager.kv_cache_map = {45: cache}
    for remainder in range(32):
        length = 32 + remainder
        worker._ctx_len_host[2] = length
        worker._ctx_unified_cache = True
        assert _has_block_space(worker, 45)
        worker._ctx_unified_cache = False
        for cache.capacity in (length + 7, 200):
            assert _has_block_space(worker, 45) == (remainder != 25)
    cache.capacity = 1
    assert not _has_block_space(worker, 45)
