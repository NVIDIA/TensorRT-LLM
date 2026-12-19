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
"""Host-side request updates of the one-model speculative sampler."""

import types
from typing import Optional

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.speculative.spec_sampler_base import (
    SampleStateSpec,
    SampleStateTensorsSpec,
    SpecSampler,
)

pytestmark = pytest.mark.cpu_only

NUM_SLOTS = 16
PATH_LEN = 4
DRAFT_LEN = 3


def _request(slot: Optional[int], state=LlmRequestState.GENERATION_IN_PROGRESS):
    request = types.SimpleNamespace(
        py_request_id=slot,
        is_dummy=False,
        py_seq_slot=slot,
        state=state,
        py_draft_tokens=[99] * DRAFT_LEN,
        py_decoding_iter=0,
        py_end_id=-1,
        py_stop_words_list=None,
        py_orig_prompt_len=0,
        py_max_new_tokens=128,
        py_return_log_probs=True,
        tokens=[],
        log_probs=[],
    )
    request.py_result = types.SimpleNamespace(
        append_log_probs=lambda values: request.log_probs.extend(values[0])
    )
    request.add_new_token = lambda token, beam_idx: request.tokens.append(token)
    request.get_num_tokens = lambda beam_idx: len(request.tokens)
    return request


@pytest.mark.parametrize("with_nonfinite", [False, True])
@pytest.mark.parametrize("verify_lens", [None, [3, 2, 1, 2]])
@pytest.mark.parametrize("with_log_probs", [False, True])
def test_update_requests_reads_each_request_slot_row(verify_lens, with_log_probs, with_nonfinite):
    """Rows of scattered slots in a larger store must reach the request that owns them."""
    sampler = SpecSampler.__new__(SpecSampler)
    sampler.draft_len = DRAFT_LEN
    sampler.max_accepted_path_len = PATH_LEN
    sampler.max_seq_len = 128

    new_tokens = torch.arange(PATH_LEN * NUM_SLOTS, dtype=torch.int32).reshape(
        PATH_LEN, NUM_SLOTS, 1
    )
    new_tokens_lens = torch.full((NUM_SLOTS,), PATH_LEN + 1, dtype=torch.int32)
    new_tokens_lens[[11, 0, 7]] = torch.tensor([3, 1, 2], dtype=torch.int32)
    next_draft_tokens = 1000 + torch.arange(NUM_SLOTS * DRAFT_LEN, dtype=torch.int32).reshape(
        NUM_SLOTS, DRAFT_LEN
    )
    host = SampleStateTensorsSpec(
        new_tokens=new_tokens,
        new_tokens_lens=new_tokens_lens,
        next_draft_tokens=next_draft_tokens,
        verify_lens=None if verify_lens is None else torch.tensor(verify_lens, dtype=torch.int32),
    )
    # The finished request between the others shifts list positions against slot rows.
    requests = [
        _request(11),
        _request(None, LlmRequestState.GENERATION_COMPLETE),
        _request(0),
        _request(7),
    ]
    if with_nonfinite:
        host.nonfinite_request_flags = torch.tensor([False, False, True, False])
        # An invalid window on a failed request must not block healthy requests.
        host.new_tokens_lens[0] = PATH_LEN + 1
        if host.verify_lens is not None:
            host.verify_lens[2] = 0
    if with_log_probs:
        host.log_probs = -torch.arange(len(requests) * PATH_LEN, dtype=torch.float32).reshape(
            len(requests), PATH_LEN
        )
    draft_lens = [3, 3, 0, 2]
    runtime_draft_len = 2
    state = SampleStateSpec(
        requests=requests,
        device=host,
        host=host,
        sampler_event=types.SimpleNamespace(synchronize=lambda: None),
        runtime_draft_len=runtime_draft_len,
        draft_lens=draft_lens,
    )

    sampler.update_requests(state)

    assert state.nonfinite_requests == ([requests[2]] if with_nonfinite else [])
    skipped_indices = {1, 2} if with_nonfinite else {1}
    for request_index in skipped_indices:
        skipped = requests[request_index]
        assert skipped.tokens == []
        assert skipped.py_draft_tokens == [99] * DRAFT_LEN
        assert skipped.py_decoding_iter == 0
        assert skipped.log_probs == []
    for request_index in sorted({0, 1, 2, 3} - skipped_indices):
        request = requests[request_index]
        slot = request.py_seq_slot
        num_new_tokens = int(new_tokens_lens[slot])
        verified_len = runtime_draft_len if verify_lens is None else verify_lens[request_index] - 1
        assert request.tokens == new_tokens[:num_new_tokens, slot, 0].tolist()
        assert request.py_num_accepted_draft_tokens == num_new_tokens - 1
        assert request.py_num_draft_tokens_verified == min(draft_lens[request_index], verified_len)
        assert request.py_rewind_len == verified_len - (num_new_tokens - 1)
        assert request.py_draft_tokens == next_draft_tokens[slot, :runtime_draft_len].tolist()
        assert request.py_decoding_iter == 1
        expected_log_probs = (
            host.log_probs[request_index, :num_new_tokens].tolist() if with_log_probs else []
        )
        assert request.log_probs == expected_log_probs
