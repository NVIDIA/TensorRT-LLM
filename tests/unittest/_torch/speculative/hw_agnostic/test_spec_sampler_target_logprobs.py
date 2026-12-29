# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each request gets exactly the target logprobs of the tokens it emitted, in order."""

import pickle
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm import SamplingParams
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.speculative.spec_sampler_base import (
    SampleStateSpec,
    SampleStateTensorsSpec,
    SpecSampler,
)
from tensorrt_llm._torch.speculative.target_logprobs import OUTPUT_KEY, UNAVAILABLE_KEY

pytestmark = pytest.mark.cpu_only

DRAFT_LEN = 3
WIDTH = DRAFT_LEN + 1
SLOTS = 8
END_ID = 9


def _request(request_id, slot, *, logprobs, end_id=None):
    request = LlmRequest(
        request_id=request_id,
        seq_slot=slot,
        max_new_tokens=100,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        is_streaming=False,
        end_id=end_id,
        return_log_probs=logprobs,
        logprobs_simple_format=logprobs,
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    return request


def test_scores_follow_their_request_not_the_batch_order(monkeypatch):
    sampler = SpecSampler.__new__(SpecSampler)
    sampler.max_seq_len = 1000
    sampler.draft_len = DRAFT_LEN
    sampler.max_accepted_path_len = WIDTH
    monkeypatch.setattr(sampler, "_copy_to_host", lambda tensor: tensor.clone(), raising=False)

    # Sampling requests, in batch order, with slots out of that order: a request whose prefill ends this step
    # (one token), a decode request that stops after its second accepted token, and one that did not ask.
    prefill_done = _request(10, slot=5, logprobs=True)
    decode = _request(11, slot=2, logprobs=True, end_id=END_ID)
    silent = _request(12, slot=7, logprobs=False)
    sampling_requests = [prefill_done, decode, silent]

    # The forward scored four rows; the first belongs to a request still in the middle of its prefill (skipped).
    scores = -(torch.arange(4 * WIDTH, dtype=torch.float32).reshape(4, WIDTH) + 1) / 10
    host_scores, unscored = sampler._copy_target_logprobs_to_host(
        {OUTPUT_KEY: scores}, sampling_requests, 1
    )
    assert unscored is None
    assert torch.equal(host_scores, scores[1:4])

    new_tokens = torch.zeros(WIDTH, SLOTS, 1, dtype=torch.int32)
    new_tokens[:, 5, 0] = torch.tensor([4, 0, 0, 0])
    new_tokens[:, 2, 0] = torch.tensor([4, END_ID, 6, 7])
    new_tokens[:, 7, 0] = torch.tensor([4, 5, 6, 0])
    new_tokens_lens = torch.zeros(SLOTS, dtype=torch.int32)
    new_tokens_lens[5], new_tokens_lens[2], new_tokens_lens[7] = 1, 4, 3
    host = SampleStateTensorsSpec(
        new_tokens=new_tokens,
        new_tokens_lens=new_tokens_lens,
        next_draft_tokens=torch.zeros(SLOTS, DRAFT_LEN, dtype=torch.int32),
    )
    state = SampleStateSpec(
        requests=sampling_requests,
        device=host,
        host=host,
        sampler_event=SimpleNamespace(synchronize=lambda: None),
        runtime_draft_len=DRAFT_LEN,
        draft_lens=[DRAFT_LEN] * 3,
    )
    host.log_probs = host_scores
    # Under pipeline parallelism only the host tensors cross the ring: a pipeline stage that did not sample
    # appends from the copy it received.
    host = pickle.loads(pickle.dumps(host))
    state.host = host
    sampler.update_requests(state)

    assert prefill_done.py_result.log_probs == [scores[1, :1].tolist()]
    # The stop token ends the loop after two tokens: two scores, not four.
    assert decode.py_result.log_probs == [scores[2, :2].tolist()]
    assert silent.py_result.log_probs is None


def test_a_step_without_scores_ends_only_the_requests_that_asked():
    """When the forward published no scores, the copy returns the ids of the requests that asked instead of
    raising, and update_requests ends exactly those requests while the others continue normally."""
    sampler = SpecSampler.__new__(SpecSampler)
    sampler.max_seq_len = 1000
    sampler.draft_len = DRAFT_LEN
    sampler.max_accepted_path_len = WIDTH
    asking, silent = _request(1, slot=0, logprobs=True), _request(2, slot=1, logprobs=False)
    scores, unscored = sampler._copy_target_logprobs_to_host(
        {UNAVAILABLE_KEY: "ragged verification windows are not supported"}, [asking, silent], 0
    )
    assert scores is None and unscored == [1]

    new_tokens = torch.zeros(WIDTH, SLOTS, 1, dtype=torch.int32)
    new_tokens[:2, :2, 0] = torch.tensor([[4, 5], [6, 7]])
    new_tokens_lens = torch.zeros(SLOTS, dtype=torch.int32)
    new_tokens_lens[:2] = 2
    host = SampleStateTensorsSpec(
        new_tokens=new_tokens,
        new_tokens_lens=new_tokens_lens,
        next_draft_tokens=torch.zeros(SLOTS, DRAFT_LEN, dtype=torch.int32),
        unscored_request_ids=unscored,
    )
    sampler.update_requests(
        SampleStateSpec(
            requests=[asking, silent],
            device=host,
            host=host,
            sampler_event=SimpleNamespace(synchronize=lambda: None),
            runtime_draft_len=DRAFT_LEN,
            draft_lens=[DRAFT_LEN] * 2,
        )
    )
    assert asking.state == LlmRequestState.GENERATION_COMPLETE
    assert asking.py_result.log_probs is None
    assert silent.state == LlmRequestState.GENERATION_IN_PROGRESS
    assert silent.get_last_tokens(0) == 7


def test_sampling_capabilities_reflects_model_logprobs_check():
    sampler = SpecSampler.__new__(SpecSampler)
    sampler._fused_sampling = True
    sampler._logit_edits_unsupported = None
    sampler._enable_penalty = False
    sampler._penalty_unsupported_reason = None
    sampler._target_logprobs_unsupported = None
    sampler._model_logprobs_check = None

    assert sampler.sampling_capabilities().raw_logprobs is True

    sampler.bind_model_logprobs_check(lambda: "model cannot score speculative step")
    assert sampler.sampling_capabilities().raw_logprobs is False
