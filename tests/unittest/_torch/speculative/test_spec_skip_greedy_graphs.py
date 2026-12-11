# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the opt-in ``TRTLLM_SPEC_SKIP_GREEDY_GRAPHS`` knob.

With the knob on, ``_scan_one_model_sampling`` resolves every batch to the
advanced-sampling variant, so the CUDA graph key never names the greedy
variant and the runner does not capture it. With the knob off the local /
group-synchronized value is unchanged.
"""

import time
import types

import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.speculative.interface import (
    SPEC_SKIP_GREEDY_GRAPHS_ENV,
    SpecMetadata,
    spec_skip_greedy_graphs,
)


def _fake_request(temperature=None, slot=0):
    return types.SimpleNamespace(
        sampling_config=types.SimpleNamespace(
            temperature=temperature, top_k=None, top_p=None, min_p=None
        ),
        state=LlmRequestState.GENERATION_IN_PROGRESS,
        py_seq_slot=slot,
    )


def _fake_meta(group_all_greedy_sample=None):
    return types.SimpleNamespace(
        runtime_draft_len=7,
        is_ragged_verify=False,
        dummy_slot_row=0,
        spec_dec_mode=types.SimpleNamespace(use_one_engine=lambda: True),
        group_all_greedy_sample=group_all_greedy_sample,
    )


def _scan(meta, requests):
    return SpecMetadata._scan_one_model_sampling(meta, requests)


def _batch(batch_size, num_greedy):
    return [
        _fake_request(temperature=None if i < num_greedy else 1.0, slot=i)
        for i in range(batch_size)
    ]


@pytest.mark.parametrize("batch_size", list(range(1, 33)))
def test_knob_off_keeps_local_value(monkeypatch, batch_size):
    monkeypatch.delenv(SPEC_SKIP_GREEDY_GRAPHS_ENV, raising=False)
    meta = _fake_meta()
    _scan(meta, _batch(batch_size, batch_size))
    assert meta.is_all_greedy_sample is True
    _scan(meta, _batch(batch_size, batch_size - 1))
    assert meta.is_all_greedy_sample is False


@pytest.mark.parametrize("batch_size", list(range(1, 33)))
@pytest.mark.parametrize("group", [None, True, False])
def test_knob_on_always_advanced(monkeypatch, batch_size, group):
    monkeypatch.setenv(SPEC_SKIP_GREEDY_GRAPHS_ENV, "1")
    for num_greedy in (0, batch_size // 2, batch_size):
        meta = _fake_meta(group_all_greedy_sample=group)
        normalized, slots = _scan(meta, _batch(batch_size, num_greedy))
        assert meta.is_all_greedy_sample is False
        assert len(normalized) == batch_size
        assert slots == list(range(batch_size))


@pytest.mark.parametrize("batch_size", [1, 16, 32])
def test_knob_does_not_change_per_row_params(monkeypatch, batch_size):
    """The per-row sampling params (greedy sentinels included) are identical."""
    requests = _batch(batch_size, batch_size // 2)
    monkeypatch.delenv(SPEC_SKIP_GREEDY_GRAPHS_ENV, raising=False)
    off = _scan(_fake_meta(), requests)
    monkeypatch.setenv(SPEC_SKIP_GREEDY_GRAPHS_ENV, "1")
    on = _scan(_fake_meta(), requests)
    assert off == on


def test_knob_values(monkeypatch):
    monkeypatch.delenv(SPEC_SKIP_GREEDY_GRAPHS_ENV, raising=False)
    assert spec_skip_greedy_graphs() is False
    monkeypatch.setenv(SPEC_SKIP_GREEDY_GRAPHS_ENV, "0")
    assert spec_skip_greedy_graphs() is False
    monkeypatch.setenv(SPEC_SKIP_GREEDY_GRAPHS_ENV, "1")
    assert spec_skip_greedy_graphs() is True


def test_knob_lookup_cost(monkeypatch):
    """Per-step host cost of the knob lookup (one environ read per scan)."""
    monkeypatch.setenv(SPEC_SKIP_GREEDY_GRAPHS_ENV, "1")
    n = 100000
    start = time.perf_counter()
    for _ in range(n):
        spec_skip_greedy_graphs()
    per_call_us = (time.perf_counter() - start) / n * 1e6
    assert per_call_us < 20.0
