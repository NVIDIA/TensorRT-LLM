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
"""A forced decoder prefix (e.g. BART's forced BOS) only prefixes real output.

A request cancelled before its first token, whether still queued or already active,
gets a zero-token CANCELLED response. Its output stays empty, so token ids and
logprobs keep the same length for callers such as the serve post-processors.
"""

from types import SimpleNamespace
from typing import Optional

import pytest

from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.llmapi.engine_client.result import GenerationResultBase
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only

FORCED_BOS = 2


def _result(streaming: bool) -> GenerationResultBase:
    sampling_params = SamplingParams(max_tokens=8, logprobs=0, logprobs_simple_format=True)
    sampling_params._decoder_output_token_prefix = (FORCED_BOS,)
    # Streaming only selects the prefix when the input is not already excluded.
    sampling_params.exclude_input_from_output = not streaming
    result = GenerationResultBase(id=1, sampling_params=sampling_params)
    result._streaming = streaming
    return result


def _response(
    token_ids: list[int],
    finish_reason: FinishReason,
    log_probs: Optional[list[float]],
    is_final: bool,
) -> SimpleNamespace:
    return SimpleNamespace(
        has_error=lambda: False,
        result=SimpleNamespace(
            is_final=is_final,
            context_phase_params=None,
            decoding_iter=1,
            cached_tokens=0,
            avg_decoded_tokens_per_iter=1.0,
            finish_reasons=[finish_reason],
            output_token_ids=[token_ids],
            request_perf_metrics=None,
            sequence_index=0,
            cum_log_probs=None,
            log_probs=None if log_probs is None else [log_probs],
            per_pos_drafted=None,
            per_pos_accepted=None,
            spec_dec_totals=None,
            generation_logits=None,
            additional_context_outputs=None,
            additional_generation_outputs=None,
            time_breakdown_metrics=None,
            context_logits=None,
        ),
    )


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("log_probs", [None, []], ids=["no_logprobs", "empty_logprobs"])
def test_cancel_before_first_token_has_no_forced_prefix(
    streaming: bool, log_probs: Optional[list[float]]
) -> None:
    result = _result(streaming)
    result._handle_response(_response([], FinishReason.CANCELLED, log_probs, is_final=True))

    output = result.outputs[0]
    assert output.finish_reason == "cancelled"
    assert output.token_ids == []
    assert output.logprobs == []


def test_beam_search_cancel_before_first_token_has_no_forced_prefix() -> None:
    sampling_params = SamplingParams(max_tokens=8, n=2, best_of=2, use_beam_search=True, logprobs=0)
    sampling_params._decoder_output_token_prefix = (FORCED_BOS,)
    result = GenerationResultBase(id=1, sampling_params=sampling_params)
    response = _response([], FinishReason.CANCELLED, None, is_final=True)
    response.result.output_token_ids = [[], []]
    response.result.finish_reasons = [FinishReason.CANCELLED] * 2
    result._handle_response(response)

    assert [(o.token_ids, o.logprobs) for o in result.outputs] == [([], []), ([], [])]


@pytest.mark.parametrize("finish_reason", [FinishReason.END_ID, FinishReason.CANCELLED])
def test_forced_prefix_kept_on_finished_output(finish_reason: FinishReason) -> None:
    result = _result(streaming=False)
    result._handle_response(_response([5, 6], finish_reason, [-0.1, -0.2], is_final=True))

    output = result.outputs[0]
    assert output.token_ids == [FORCED_BOS, 5, 6]
    assert output.logprobs == [0.0, -0.1, -0.2]


def test_forced_prefix_kept_when_cancelled_after_a_token() -> None:
    result = _result(streaming=True)
    result._handle_response(_response([5], FinishReason.NOT_FINISHED, [-0.1], is_final=False))
    result._handle_response(_response([], FinishReason.CANCELLED, [], is_final=True))

    output = result.outputs[0]
    assert output.finish_reason == "cancelled"
    assert output.token_ids == [FORCED_BOS, 5]
    assert output.logprobs == [0.0, -0.1]


def test_variable_beam_width_array_reports_cumulatively() -> None:
    """Variable-width beam schedules widening past 1 report cumulative outputs."""
    from tensorrt_llm.executor.logprobs import Logprob

    widening = SamplingParams(
        max_tokens=8,
        n=1,
        best_of=1,
        use_beam_search=True,
        beam_width_array=[1, 2],
        logprobs=0,
    )
    res_wide = GenerationResultBase(id=1, sampling_params=widening)
    res_wide._streaming = True
    assert res_wide._logprobs_reported_cumulatively is True
    lp1 = [{5: Logprob(-0.1, 1)}, {6: Logprob(-0.2, 1)}]
    lp2 = [{5: Logprob(-0.1, 1)}, {7: Logprob(-0.3, 1)}, {8: Logprob(-0.4, 1)}]
    res_wide._handle_response(_response([5, 6], FinishReason.NOT_FINISHED, lp1, is_final=False))
    res_wide._handle_response(_response([5, 7, 8], FinishReason.END_ID, lp2, is_final=True))
    assert res_wide.outputs[0].token_ids == [5, 7, 8]
    assert res_wide.outputs[0].logprobs == lp2

    for array in (None, [], [1, 1]):
        fixed_one = SamplingParams(
            max_tokens=8, n=1, best_of=1, use_beam_search=True, beam_width_array=array, logprobs=0
        )
        res_fixed = GenerationResultBase(id=2, sampling_params=fixed_one)
        assert res_fixed._logprobs_reported_cumulatively is False

    # Matches C++ checkBeamWidthArray even when use_beam_search=False.
    non_beam_wide = SamplingParams(
        max_tokens=8, n=1, best_of=1, use_beam_search=False, beam_width_array=[1, 2]
    )
    assert (
        GenerationResultBase(id=3, sampling_params=non_beam_wide)._logprobs_reported_cumulatively
        is True
    )
