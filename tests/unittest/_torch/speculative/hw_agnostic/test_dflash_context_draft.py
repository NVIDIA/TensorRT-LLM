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
"""DFlash context-pass draft (TRTLLM_DFLASH_CONTEXT_DRAFT): which context rows are drafted, and
that the next step's padding one-hot leaves a drafted slot's draft-prob row alone."""

from types import SimpleNamespace

import torch

from tensorrt_llm._torch.speculative.dflash import context_draft_start
from tensorrt_llm._torch.speculative.interface import SpecMetadata

ENV = "TRTLLM_DFLASH_CONTEXT_DRAFT"


def test_context_draft_start_takes_the_trailing_run_of_stored_last_chunks():
    # Rows 2 and 3 end their prompt here and were stored.
    assert context_draft_start(4, [False, False, True, True], {0, 1, 2, 3}) == 2
    # A row that was not stored breaks the run.
    assert context_draft_start(4, [True, True, True, True], {0, 1, 3}) == 3
    assert context_draft_start(4, [True, True, True, True], {0, 1, 2, 3}) == 0
    # No row ends its prompt here.
    assert context_draft_start(2, [False, False], {0, 1}) == 2


def test_context_draft_start_without_context_state_drafts_nothing():
    assert context_draft_start(2, None, {0, 1}) == 2
    assert context_draft_start(2, [True, True], None) == 2
    assert context_draft_start(2, [True], {0, 1}) == 2


def test_record_context_rows_flags_last_chunks_and_skips_context_only_requests():
    def request(init, last, context_only=False):
        return SimpleNamespace(
            is_context_init_state=init,
            is_last_context_chunk=last,
            is_context_only_request=context_only,
        )

    metadata = SimpleNamespace(context_last_chunk=None, context_row_slot_ids=None)
    requests = [request(True, False), request(True, True), request(True, True, True)]
    requests += [request(False, False)]
    SpecMetadata._record_context_rows(metadata, requests, [4, 2, 7, 1])

    assert metadata.context_last_chunk == [False, True, False]
    assert metadata.context_row_slot_ids == [4, 2, 7]


def _padding_metadata(drafted):
    return SimpleNamespace(
        use_rejection_sampling=True,
        draft_probs=torch.full((5, 4, 8), 0.5),
        draft_probs_vocab_size=6,
        draft_probs_last_dim=0,
        context_draft_state={"drafted_slots": frozenset(drafted)},
    )


def test_padding_onehot_keeps_the_rows_of_drafted_context_slots(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    metadata = _padding_metadata({1})

    SpecMetadata.write_padding_onehot_draft_probs(metadata, [3, 1], 3)

    assert torch.all(metadata.draft_probs[1] == 0.5)
    assert metadata.draft_probs[3, 0, 0] == 1.0
    assert "drafted_slots" not in metadata.context_draft_state


def test_padding_onehot_is_unchanged_with_the_knob_off(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    metadata = _padding_metadata({1})

    SpecMetadata.write_padding_onehot_draft_probs(metadata, [3, 1], 3)

    assert metadata.draft_probs[1, 0, 0] == 1.0
