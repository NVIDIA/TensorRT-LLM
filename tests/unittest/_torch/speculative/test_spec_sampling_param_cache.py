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
"""The one-model sampling buffers equal the per-request / per-row Python expansion."""

import itertools
import random
import types

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpeculativeDecodingMode

DRAFT_LEN = 3
# Every request object is a distinct request: the sampling scan is reused for the same request ids.
_REQUEST_IDS = itertools.count(1000)


class _Request:
    def __init__(self, slot, *, temperature=None, top_k=None, top_p=None, seed=None):
        self.sampling_config = types.SimpleNamespace(
            temperature=temperature, top_k=top_k, top_p=top_p, min_p=None, seed=seed
        )
        self.state = LlmRequestState.GENERATION_IN_PROGRESS
        self.py_seq_slot = slot
        self.py_request_id = next(_REQUEST_IDS)
        self.py_spec_sampling_params = None
        self.py_logits_post_processors = None


def _batch(rng, n):
    requests = []
    for slot in range(n):
        kind = rng.choice(["greedy", "t1", "topk", "seeded"])
        if kind == "greedy":
            request = _Request(slot)
        elif kind == "t1":
            request = _Request(slot, temperature=1.0, top_p=1.0, top_k=0)
        elif kind == "topk":
            request = _Request(slot, temperature=0.7, top_k=20, top_p=0.9)
        else:
            request = _Request(slot, temperature=1.0, seed=rng.randrange(1 << 64))
        if rng.random() < 0.2:
            request.state = LlmRequestState.CONTEXT_INIT
        requests.append(request)
    return requests


def _metadata(max_num_requests=64):
    metadata = SpecMetadata(
        max_num_requests=max_num_requests,
        max_draft_len=DRAFT_LEN,
        max_total_draft_tokens=DRAFT_LEN,
        spec_dec_mode=SpeculativeDecodingMode.MTP,
    )
    metadata.runtime_draft_len = DRAFT_LEN
    return metadata


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("seed", [0])
def test_sampling_buffers_match_the_per_request_expansion(seed):
    rng = random.Random(seed)
    metadata = _metadata()
    for step in range(6):
        requests = _batch(rng, rng.randrange(1, 40))
        metadata.populate_sampling_params_for_one_model(requests)
        if metadata.is_all_greedy_sample:
            continue
        normalized, _ = metadata._scan_one_model_sampling(requests)
        per_token = [[], [], [], []]
        for *values, n in normalized:
            for column, value in zip(per_token, values):
                column.extend(value for _ in range(n))
        rows, n = len(per_token[0]), len(requests)
        dtypes = (torch.float32, torch.int32, torch.float32, torch.float32)
        per_request = (
            metadata.request_temperatures,
            metadata.request_top_ks,
            metadata.request_top_ps,
            metadata.request_min_ps,
        )
        for column, (buffer, dtype) in enumerate(zip(per_request, dtypes)):
            want = torch.tensor([v[column] for v in normalized], dtype=dtype)
            assert torch.equal(buffer[:n].cpu(), want), f"step {step}"
        expanded = (metadata.temperatures, metadata.top_ks, metadata.top_ps, metadata.min_ps)
        for buffer, dtype, values in zip(expanded, dtypes, per_token):
            assert torch.equal(buffer[:rows].cpu(), torch.tensor(values, dtype=dtype)), (
                f"step {step}"
            )
        disable = torch.iinfo(torch.int32).max
        assert metadata.top_k_max == max(
            (v[1] for v in normalized if 0 < v[1] < disable), default=0
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_logit_shift_flags_follow_the_sampler_temperatures():
    """With enable_penalty, the slot flags that gate the edited-logits shift come from the
    temperatures this step's sampler buffers hold: shifted exactly below 1."""
    rng = random.Random(0)
    metadata = _metadata()
    metadata.enable_penalty = True
    metadata.vocab_size = 16
    metadata.prepare_logit_edit_buffers()
    state = metadata.logit_edit_state
    held = {}
    for step in range(8):
        requests = []
        for slot in sorted(rng.sample(range(8), rng.randrange(1, 9))):
            if slot not in held or rng.random() < 0.5:
                # A new occupant, its sampling parameters not yet normalized.
                temperature = rng.choice([None, 0.5, 1.0, 2.0, 3e38])
                request = _Request(slot, temperature=temperature)
                request.py_embedding_bias = None
                request.py_bad_words = None
                request.is_context_init_state = False
                held[slot] = request
            requests.append(held[slot])

        metadata.populate_sampling_params_for_one_model(requests)

        if metadata.is_all_greedy_sample:
            expected = [True] * len(requests)
        else:
            temperatures = metadata.request_temperatures[: len(requests)].cpu()
            expected = (temperatures < 1.0).tolist()
        slots = torch.tensor([request.py_seq_slot for request in requests])
        assert state.shift_rows[slots.cuda(), 0].cpu().tolist() == expected, f"step {step}"
