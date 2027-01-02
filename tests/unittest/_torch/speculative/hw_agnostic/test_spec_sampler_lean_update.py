# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SpecSampler lean update_requests (RuntimeHooks.lean_request_loops): over random steps it leaves every request in
the same state as the general update."""

import random
from types import SimpleNamespace

import pytest
import torch
from _torch.speculative.hw_agnostic.test_spec_sampler_stop_criteria import (
    DRAFT_LEN,
    MAX_SEQ_LEN,
    NUM_REQUESTS,
    VOCAB,
    _request,
)

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm._torch.speculative import spec_host
from tensorrt_llm._torch.speculative.spec_sampler_base import (
    SampleStateSpec,
    SampleStateTensorsSpec,
    SpecSampler,
)

pytestmark = pytest.mark.cpu_only

NUM_STEPS = 12
_FIELDS = (
    "py_num_accepted_draft_tokens",
    "py_num_draft_tokens_verified",
    "py_rewind_len",
    "py_draft_tokens",
    "py_decoding_iter",
)


@pytest.fixture(autouse=True)
def _python_update(monkeypatch):
    """The Python updates only: the native fused update stays off."""
    for var in (spec_host.SPEC_HOST_ACCEL_ENV_VAR, spec_host.SPEC_HOST_FUSED_UPDATE_ENV_VAR):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def reasons(monkeypatch):
    """Every finish_by of the run, per request object."""
    recorded = {}
    finish_by = LlmRequest.finish_by

    def recording_finish_by(request, reason, beam):
        recorded.setdefault(id(request), []).append((reason, beam))
        finish_by(request, reason, beam)

    monkeypatch.setattr(LlmRequest, "finish_by", recording_finish_by)
    return recorded


def _sampler(lean):
    sampler = SpecSampler.__new__(SpecSampler)
    sampler.max_seq_len = MAX_SEQ_LEN
    sampler.draft_len = DRAFT_LEN
    sampler.max_accepted_path_len = DRAFT_LEN + 1
    if lean:
        sampler.enable_lean_request_loops()
    assert sampler._lean_update is lean
    return sampler


def _step(rng, batch):
    """One step's host stores (one row per slot) and its per-request windows, valid for ``batch``."""
    runtime_draft_len = rng.choice((DRAFT_LEN, DRAFT_LEN, DRAFT_LEN - 1, 0))
    new_tokens = [
        [[rng.randrange(VOCAB)] for _ in range(NUM_REQUESTS)] for _ in range(DRAFT_LEN + 1)
    ]
    draft_lens = [rng.randint(0, runtime_draft_len) for _ in batch] if rng.random() < 0.8 else None
    verify_lens = None
    if rng.random() < 0.4:
        verify_lens = [rng.randint(1, runtime_draft_len + 1) for _ in batch]
    lens = [rng.randint(1, DRAFT_LEN + 1) for _ in range(NUM_REQUESTS)]
    for index, request in enumerate(batch):
        bound = DRAFT_LEN + 1
        if verify_lens is not None:
            bound = min(bound, verify_lens[index])
            if draft_lens is not None:
                bound = min(bound, draft_lens[index] + 1)
        lens[request.py_seq_slot] = rng.randint(1, bound)
    next_drafts = [[rng.randrange(VOCAB) for _ in range(DRAFT_LEN)] for _ in range(NUM_REQUESTS)]
    return dict(
        new_tokens=new_tokens,
        lens=lens,
        next_drafts=next_drafts,
        runtime_draft_len=runtime_draft_len,
        draft_lens=draft_lens,
        verify_lens=verify_lens,
    )


def _state(requests, step, *, log_probs=None, unscored_request_ids=None):
    host = SampleStateTensorsSpec(
        new_tokens=torch.tensor(step["new_tokens"], dtype=torch.int32),
        new_tokens_lens=torch.tensor(step["lens"], dtype=torch.int32),
        next_draft_tokens=torch.tensor(step["next_drafts"], dtype=torch.int32),
        verify_lens=(
            torch.tensor(step["verify_lens"], dtype=torch.int32)
            if step["verify_lens"] is not None
            else None
        ),
        log_probs=log_probs,
        unscored_request_ids=unscored_request_ids,
    )
    return SampleStateSpec(
        requests=requests,
        device=host,
        host=host,
        sampler_event=SimpleNamespace(synchronize=lambda: None),
        runtime_draft_len=step["runtime_draft_len"],
        draft_lens=step["draft_lens"],
    )


def _snapshot(requests, reasons):
    return [
        (
            request.py_request_id,
            request.get_tokens(0),
            request.state,
            reasons.get(id(request)),
            [getattr(request, name) for name in _FIELDS],
        )
        for request in requests
    ]


@pytest.mark.parametrize("seed", range(8))
def test_lean_update_matches_general_update(seed, reasons):
    general_sampler, lean_sampler = _sampler(lean=False), _sampler(lean=True)
    general = [_request(i, random.Random(seed * 1000 + i)) for i in range(NUM_REQUESTS)]
    lean = [_request(i, random.Random(seed * 1000 + i)) for i in range(NUM_REQUESTS)]
    rng = random.Random(seed)
    for index in rng.sample(range(NUM_REQUESTS), 3):
        general[index].state = lean[index].state = LlmRequestState.GENERATION_COMPLETE
    for _ in range(NUM_STEPS):
        # A batch is a subset of the requests, in any order; finished ones stay in it.
        picked = rng.sample(range(NUM_REQUESTS), rng.randint(0, NUM_REQUESTS))
        step = _step(rng, [general[i] for i in picked])
        general_sampler.update_requests(_state([general[i] for i in picked], step))
        lean_sampler.update_requests(_state([lean[i] for i in picked], step))
        assert _snapshot(lean, reasons) == _snapshot(general, reasons)
    finished = {reason for got in reasons.values() for reason, _ in got}
    assert len(finished) >= 2, finished
