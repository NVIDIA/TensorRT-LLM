# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-model sampling scan must not reuse the result of another request that shares id, state and slot."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.speculative.interface import _sampling_scan_cache_key


def _metadata():
    return SimpleNamespace(
        is_ragged_verify=False,
        runtime_draft_len=3,
        group_all_greedy_sample=None,
        dummy_slot_row=0,
    )


def _request():
    return SimpleNamespace(
        py_request_id=8,
        py_seq_slot=0,
        state=LlmRequestState.CONTEXT_INIT,
        is_dummy_request=False,
    )


@pytest.mark.cpu_only
def test_scan_cache_key_tells_requests_with_the_same_id_apart():
    warmup_dummy, real = _request(), _request()
    metadata = _metadata()
    assert _sampling_scan_cache_key(metadata, [warmup_dummy]) != _sampling_scan_cache_key(
        metadata, [real]
    )
    assert _sampling_scan_cache_key(metadata, [real]) == _sampling_scan_cache_key(metadata, [real])


@pytest.mark.cpu_only
def test_scan_cache_key_ignores_the_address_of_a_freed_request(monkeypatch):
    """A freed request's address can go to the next request created. Every request reports the same address
    here, so a key built from ``id(request)`` would be equal and the test fails."""
    from tensorrt_llm._torch.speculative import interface

    monkeypatch.setattr(interface, "id", lambda obj: 0x1000, raising=False)
    metadata = _metadata()
    warmup, real = _request(), _request()
    warmup_key = _sampling_scan_cache_key(metadata, [warmup])
    real_key = _sampling_scan_cache_key(metadata, [real])
    assert warmup_key is not None and real_key is not None
    assert warmup_key != real_key
