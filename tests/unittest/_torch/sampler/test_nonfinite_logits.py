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
"""TorchSampler stops only the requests whose logits hold NaN or +inf."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import _util
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm._torch.pyexecutor.sampler.sampler import (
    NonfiniteLogitRows,
    SampleStateTorch,
    TorchSampler,
)
from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import SampleType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import SamplingConfig
from tensorrt_llm.llmapi.llm_args import LoadFormat
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.sampling_params import SamplingParams

VOCAB_SIZE = 16
NUM_REQUESTS = 3
BAD_REQUEST = 1


def _sampler() -> TorchSampler:
    return TorchSampler(
        TorchSampler.Args(
            max_seq_len=32,
            max_draft_len=0,
            max_num_sequences=NUM_REQUESTS,
            max_beam_width=1,
            max_total_draft_tokens=0,
            disable_overlap_scheduler=True,
        )
    )


def _requests(params: SamplingParams, no_repeat_ngram_size: int | None = None) -> list[LlmRequest]:
    requests = [
        LlmRequest(
            request_id=i,
            max_new_tokens=8,
            input_tokens=[1, 2, 3],
            sampling_config=SamplingConfig(params._get_sampling_config()),
            seq_slot=i,
            is_streaming=False,
        )
        for i in range(NUM_REQUESTS)
    ]
    for request in requests:
        request.py_no_repeat_ngram_size = no_repeat_ngram_size
    return requests


def _logits(bad_value: float | None) -> torch.Tensor:
    """Random logits with ``bad_value`` in one token of the bad request; ``None`` masks its row."""
    logits = torch.randn(NUM_REQUESTS, VOCAB_SIZE, device="cuda")
    if bad_value is None:
        logits[BAD_REQUEST] = float("-inf")
    else:
        logits[BAD_REQUEST, 5] = bad_value
    return logits


def _admit(sampler: TorchSampler, requests: list[LlmRequest]) -> None:
    admission = ScheduledRequests()
    admission.context_requests_last_chunk = list(requests)
    sampler.setup_sampler_step(admission)


def _sample(
    sampler: TorchSampler, requests: list[LlmRequest], logits: torch.Tensor, *, in_graph: bool
) -> SampleStateTorch:
    _admit(sampler, requests)
    batch = ScheduledRequests()
    batch.generation_requests = list(requests)
    outputs = {"logits": logits}
    if in_graph:
        sampler.stage_in_graph_sampling(batch, SampleType.FAST)
        sampler.sample_in_graph(outputs, SampleType.FAST)
    state = sampler.sample_async(batch, outputs, num_context_logits_prefix_sum=[0])
    sampler.update_requests(state)
    return state


def _assert_only_bad_request_stopped(
    state: SampleStateTorch, requests: list[LlmRequest], bad_prior_state: LlmRequestState
) -> None:
    assert state.nonfinite_requests == [requests[BAD_REQUEST]]
    # No token, and the state is left for the executor's failure handling to decide.
    assert requests[BAD_REQUEST].state == bad_prior_state
    assert requests[BAD_REQUEST].get_num_tokens(0) == 3
    for i, request in enumerate(requests):
        if i == BAD_REQUEST:
            continue
        assert request.state != LlmRequestState.GENERATION_COMPLETE
        assert request.get_num_tokens(0) == 4
        assert 0 <= request.get_last_tokens(0) < VOCAB_SIZE


@pytest.mark.parametrize(
    "bad_value", [float("nan"), float("inf"), None], ids=["nan", "inf", "all_masked"]
)
@pytest.mark.parametrize(
    ("params", "no_repeat_ngram_size", "in_graph"),
    [
        pytest.param(SamplingParams(), None, False, id="stable_greedy"),
        # The n-gram ban takes the batch off the stable path onto the general greedy one.
        pytest.param(SamplingParams(), 2, False, id="general_greedy"),
        pytest.param(SamplingParams(temperature=0.8, top_p=0.9), None, False, id="fused"),
        pytest.param(SamplingParams(temperature=0.8, top_k=8), None, True, id="in_graph_fused"),
    ],
)
def test_only_the_request_with_nonfinite_logits_stops(
    params: SamplingParams,
    no_repeat_ngram_size: int | None,
    in_graph: bool,
    bad_value: float | None,
) -> None:
    requests = _requests(params, no_repeat_ngram_size)
    bad_prior_state = requests[BAD_REQUEST].state

    state = _sample(_sampler(), requests, _logits(bad_value), in_graph=in_graph)
    # A device-side assert would surface here and poison the context for good.
    torch.cuda.synchronize()

    _assert_only_bad_request_stopped(state, requests, bad_prior_state)


def test_dummy_weights_fail_no_request() -> None:
    requests = _requests(SamplingParams())
    sampler = _sampler()
    sampler.fail_nonfinite_logits = False

    state = _sample(sampler, requests, _logits(float("nan")), in_graph=False)

    assert state.nonfinite_requests == []
    assert all(request.get_num_tokens(0) == 4 for request in requests)


@pytest.mark.parametrize(
    ("load_format", "fails"), [(LoadFormat.AUTO, True), (LoadFormat.DUMMY, False)]
)
def test_dummy_weights_turn_the_check_off(load_format: LoadFormat, fails: bool) -> None:
    engine = SimpleNamespace(max_seq_len=32, spec_config=None)
    llm_args = SimpleNamespace(
        load_format=load_format,
        sampler_force_async_worker=False,
        disable_overlap_scheduler=True,
        enable_speculative_beam_history_d2h=False,
    )
    with patch.object(_util, "resolve_max_num_sequences", return_value=NUM_REQUESTS):
        sampler = _util.instantiate_sampler(
            engine,
            llm_args,
            Mapping(),
            max_batch_size=NUM_REQUESTS,
            max_beam_width=1,
            speculative_config=None,
        )

    assert sampler.fail_nonfinite_logits is fails


def test_negative_infinity_is_a_legal_mask_value() -> None:
    requests = _requests(SamplingParams(temperature=0.8))

    state = _sample(_sampler(), requests, _logits(float("-inf")), in_graph=False)

    assert state.nonfinite_requests == []
    assert all(request.get_num_tokens(0) == 4 for request in requests)


def _vbws_request() -> LlmRequest:
    """A beam-search request at static width 4 that scores 2 beams on its first iteration."""
    request = LlmRequest(
        request_id=0,
        seq_slot=0,
        max_new_tokens=8,
        input_tokens=[1, 2, 3],
        end_id=-1,
        sampling_config=SamplingConfig(
            SamplingParams(
                n=4, best_of=4, use_beam_search=True, beam_width_array=[2, 4]
            )._get_sampling_config()
        ),
        is_streaming=False,
    )
    request.py_decoding_iter = request.decoding_iter = 1
    return request


def test_beam_padding_rows_are_not_checked() -> None:
    request = _vbws_request()
    num_beams = torch.tensor([1, 4], dtype=torch.int32)
    num_steps = torch.tensor([1, 1], dtype=torch.int32)

    # A context request's single row, then the beam request's live and padding rows.
    live = TorchSampler._live_beam_rows([request, request], num_beams, num_steps)
    assert live.tolist() == [True, True, True, False, False]

    request.py_decoding_iter = request.decoding_iter = 2
    assert TorchSampler._live_beam_rows([request, request], num_beams, num_steps) is None


@pytest.mark.parametrize(("bad_row", "flagged"), [(1, [0]), (3, [])], ids=["live", "padding"])
def test_beam_search_flags_only_live_beam_rows(bad_row: int, flagged: list[int]) -> None:
    sampler = TorchSampler(
        TorchSampler.Args(
            max_seq_len=32,
            max_draft_len=0,
            max_num_sequences=1,
            max_beam_width=4,
            max_total_draft_tokens=0,
            disable_overlap_scheduler=True,
        )
    )
    request = _vbws_request()
    _admit(sampler, [request])
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    batch = ScheduledRequests()
    batch.generation_requests = [request]
    # The forward lays out the static width: rows 0-1 are live beams, 2-3 padding.
    logits = torch.randn(4, VOCAB_SIZE, device="cuda")
    logits[bad_row, 5] = float("nan")

    state = sampler.sample_async(batch, {"logits": logits}, num_context_logits_prefix_sum=[0])
    torch.cuda.synchronize()

    assert state.host.nonfinite_rows.request_indices() == flagged


@pytest.mark.parametrize("beam_width", [1, 2], ids=["logprobs", "beam_search_logprobs"])
def test_a_flagged_request_keeps_its_tokens_and_logprobs(beam_width: int) -> None:
    sampler = TorchSampler(
        TorchSampler.Args(
            max_seq_len=32,
            max_draft_len=0,
            max_num_sequences=2,
            max_beam_width=beam_width,
            max_total_draft_tokens=0,
            disable_overlap_scheduler=True,
        )
    )
    params = SamplingParams(n=beam_width, best_of=beam_width, use_beam_search=beam_width > 1)
    requests = [
        LlmRequest(
            request_id=i,
            seq_slot=i,
            max_new_tokens=8,
            input_tokens=[1, 2, 3],
            end_id=-1,
            sampling_config=SamplingConfig(params._get_sampling_config()),
            is_streaming=False,
            return_log_probs=True,
            num_logprobs=0 if beam_width > 1 else 1,
        )
        for i in range(2)
    ]
    _admit(sampler, requests)
    for request in requests:
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        request.py_decoding_iter = request.decoding_iter = 1
    flagged, healthy = requests
    batch = ScheduledRequests()
    batch.generation_requests = list(requests)
    logits = torch.randn(2 * beam_width, VOCAB_SIZE, device="cuda")
    logits[0, 5] = float("nan")

    state = sampler.sample_async(batch, {"logits": logits}, num_context_logits_prefix_sum=[0])
    sampler.update_requests(state)

    assert state.nonfinite_requests == [flagged]
    assert flagged.state == LlmRequestState.GENERATION_IN_PROGRESS
    assert flagged.py_decoding_iter == 1
    assert flagged.get_num_tokens(0) == 3
    assert not flagged.py_result.log_probs
    assert healthy.py_decoding_iter == 2
    assert healthy.get_num_tokens(0) == 4
    assert len(healthy.py_result.log_probs[0]) == 1


def test_flagged_rows_map_to_their_requests() -> None:
    rows = NonfiniteLogitRows(
        flags=torch.tensor([False, False, False, True, True, False]),
        rows_per_request=torch.tensor([1, 2, 3], dtype=torch.int32),
    )
    assert rows.request_indices() == [2]

    rows = NonfiniteLogitRows(flags=torch.tensor([True, False, True]))
    assert rows.request_indices() == [0, 2]

    assert NonfiniteLogitRows(flags=torch.zeros(4, dtype=torch.bool)).request_indices() == []


def test_graph_replays_report_each_steps_own_flagged_row() -> None:
    sampler = _sampler()
    requests = _requests(SamplingParams(temperature=0.8, top_k=8))
    _admit(sampler, requests)
    batch = ScheduledRequests()
    batch.generation_requests = list(requests)
    logits = torch.randn(NUM_REQUESTS, VOCAB_SIZE, device="cuda")
    outputs = {"logits": logits}

    sampler.stage_in_graph_sampling(batch, SampleType.FAST)
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        sampler.sample_in_graph(outputs, SampleType.FAST)
    torch.cuda.current_stream().wait_stream(side_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sampler.sample_in_graph(outputs, SampleType.FAST)

    # Both steps are sampled before either is applied, as the overlap scheduler does.
    states = []
    for bad_request in (0, 2):
        sampler.stage_in_graph_sampling(batch, SampleType.FAST)
        logits.copy_(torch.randn(NUM_REQUESTS, VOCAB_SIZE, device="cuda"))
        logits[bad_request, 5] = float("nan")
        graph.replay()
        states.append(sampler.sample_async(batch, outputs, num_context_logits_prefix_sum=[0]))
    torch.cuda.synchronize()

    assert [state.host.nonfinite_rows.request_indices() for state in states] == [[0], [2]]
