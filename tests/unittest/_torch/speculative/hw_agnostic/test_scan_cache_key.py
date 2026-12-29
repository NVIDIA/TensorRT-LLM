# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-model sampling scan must not reuse the result of another request that shares id, state and slot."""

from types import SimpleNamespace

import pytest

from tensorrt_llm import SamplingParams
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.speculative.interface import _sampling_scan_cache_key


def _request(**sampling):
    request = LlmRequest(
        request_id=8,
        seq_slot=0,
        max_new_tokens=16,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(SamplingParams(**sampling)._get_sampling_config()),
        is_streaming=False,
    )
    request.state = LlmRequestState.CONTEXT_INIT
    return request


@pytest.mark.cpu_only
def test_scan_cache_key_tells_requests_with_the_same_id_apart():
    """A warmup request and the first real request share id, state and slot (the bug scanned the real one as
    greedy). Their keys must differ, and a request's own key must be stable so the cache still hits."""
    metadata = SimpleNamespace(
        is_ragged_verify=False,
        runtime_draft_len=3,
        group_all_greedy_sample=None,
        dummy_slot_row=0,
    )
    warmup, real = _request(), _request(temperature=0.8)
    warmup_key = _sampling_scan_cache_key(metadata, [warmup])
    real_key = _sampling_scan_cache_key(metadata, [real])
    assert warmup_key is not None and real_key is not None
    assert warmup_key != real_key
    assert real_key == _sampling_scan_cache_key(metadata, [real])
