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


class _TestResult(GenerationResultBase):
    _streaming: bool
    _generation_request: SimpleNamespace
    prompt_token_ids: list[int]


def _result(streaming: bool) -> _TestResult:
    sampling_params = SamplingParams(max_tokens=8, logprobs=0, logprobs_simple_format=True)
    sampling_params._decoder_output_token_prefix = (FORCED_BOS,)
    # Streaming only selects the prefix when the input is not already excluded.
    sampling_params.exclude_input_from_output = not streaming
    result = _TestResult(id=1, sampling_params=sampling_params)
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
@pytest.mark.parametrize("wire_echo", [False, True], ids=["native", "wire_echo"])
def test_cancel_before_first_token_has_no_forced_prefix(
    streaming: bool, log_probs: Optional[list[float]], wire_echo: bool
) -> None:
    result = _result(streaming)
    if wire_echo:
        result.sampling_params.exclude_input_from_output = False
        result._generation_request = SimpleNamespace(
            _wire_generated_only=True, prompt_token_ids=[0, FORCED_BOS]
        )
        result.prompt_token_ids = [0, FORCED_BOS]
    result._handle_response(_response([], FinishReason.CANCELLED, log_probs, is_final=True))

    output = result.outputs[0]
    assert output.finish_reason == "cancelled"
    # Non-streaming with exclude_input_from_output=False echoes the prompt (matching C++),
    # while streaming or exclude_input_from_output=True keeps the cancelled chunk empty.
    expected_tokens = [0, FORCED_BOS] if (wire_echo and not streaming) else []
    assert output.token_ids == expected_tokens
    assert output.length == 0
    assert output.logprobs == []


@pytest.mark.parametrize("streaming", [False, True])
def test_cancel_before_first_token_prompt_echo_matches_native(streaming: bool) -> None:
    """Decoder-only prompt echo on zero-token CANCELLED matches native in both streaming modes."""
    prompt = [31, 47]
    native_sp = SamplingParams(
        max_tokens=8, logprobs=0, logprobs_simple_format=True, exclude_input_from_output=False
    )
    native = _TestResult(id=1, sampling_params=native_sp)
    native._streaming = streaming
    native.prompt_token_ids = prompt
    # Native C++ includes prompt tokens in non-streaming CANCELLED, empty in streaming CANCELLED.
    native_tokens = [] if streaming else list(prompt)
    native._handle_response(_response(native_tokens, FinishReason.CANCELLED, [], is_final=True))

    wire_sp = SamplingParams(
        max_tokens=8, logprobs=0, logprobs_simple_format=True, exclude_input_from_output=False
    )
    wire = _TestResult(id=2, sampling_params=wire_sp)
    wire._streaming = streaming
    wire._generation_request = SimpleNamespace(_wire_generated_only=True, prompt_token_ids=prompt)
    wire.prompt_token_ids = prompt
    wire._handle_response(_response([], FinishReason.CANCELLED, [], is_final=True))

    assert wire.outputs[0].finish_reason == native.outputs[0].finish_reason == "cancelled"
    assert wire.outputs[0].token_ids == native.outputs[0].token_ids
    assert wire.outputs[0].logprobs == native.outputs[0].logprobs == []


@pytest.mark.parametrize("streaming", [False, True])
def test_wire_echo_preserves_forced_bos_length_and_logprob(streaming: bool) -> None:
    """BART/mBART streaming and non-streaming wire echo keep forced BOS in length and logprobs."""
    result = _result(streaming=streaming)
    result.sampling_params.exclude_input_from_output = False
    result._generation_request = SimpleNamespace(
        _wire_generated_only=True, prompt_token_ids=[0, FORCED_BOS]
    )
    result.prompt_token_ids = [0, FORCED_BOS]
    result._handle_response(_response([5], FinishReason.END_ID, [-0.2], is_final=True))

    output = result.outputs[0]
    assert output.token_ids == [0, FORCED_BOS, 5]
    assert output.length == 2
    assert output.logprobs == [0.0, -0.2]


def test_wire_echo_cumulative_beam_swap_keeps_diffs_aligned() -> None:
    """Cumulative beam swap with wire echo rewinds both token and logprob watermarks."""
    from tensorrt_llm.executor.logprobs import Logprob

    sampling_params = SamplingParams(
        max_tokens=8,
        n=1,
        best_of=2,
        use_beam_search=True,
        logprobs=0,
        exclude_input_from_output=False,
    )
    sampling_params._decoder_output_token_prefix = (FORCED_BOS,)
    result = _TestResult(id=1, sampling_params=sampling_params)
    result._streaming = True
    result._generation_request = SimpleNamespace(
        _wire_generated_only=True, prompt_token_ids=[0, FORCED_BOS]
    )
    result.prompt_token_ids = [0, FORCED_BOS]

    lp5 = [{5: Logprob(-0.2, 1)}]
    result._handle_response(_response([5], FinishReason.NOT_FINISHED, lp5, is_final=False))
    assert result.outputs[0].token_ids == [0, FORCED_BOS, 5]
    assert len(result.outputs[0].logprobs) == 2

    # Winning beam switches from [5] to [6, 7]: both token_ids_diff and logprobs_diff must align.
    lp67 = [{6: Logprob(-0.3, 1)}, {7: Logprob(-0.4, 1)}]
    result._handle_response(_response([6, 7], FinishReason.END_ID, lp67, is_final=True))
    output = result.outputs[0]
    assert output.token_ids == [0, FORCED_BOS, 6, 7]
    assert output.token_ids_diff == [6, 7]
    assert len(output.logprobs) == 3
    assert output.logprobs_diff == lp67


def test_beam_search_cancel_before_first_token_has_no_forced_prefix() -> None:
    sampling_params = SamplingParams(max_tokens=8, n=2, best_of=2, use_beam_search=True, logprobs=0)
    sampling_params._decoder_output_token_prefix = (FORCED_BOS,)
    result = _TestResult(id=1, sampling_params=sampling_params)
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
    assert res_wide.outputs[0].token_ids_diff == [7, 8]
    assert res_wide.outputs[0].logprobs == lp2
    assert res_wide.outputs[0].logprobs_diff == lp2[1:]

    # Fixed width-1 schedules stay incremental for both tokens and logprobs.
    for array in (None, [], [1, 1]):
        fixed_one = SamplingParams(
            max_tokens=8, n=1, best_of=1, use_beam_search=True, beam_width_array=array, logprobs=0
        )
        res_fixed = GenerationResultBase(id=2, sampling_params=fixed_one)
        res_fixed._streaming = True
        assert res_fixed._logprobs_reported_cumulatively is False
        res_fixed._handle_response(
            _response([5], FinishReason.NOT_FINISHED, [{5: Logprob(-0.1, 1)}], is_final=False)
        )
        res_fixed._handle_response(
            _response([6], FinishReason.END_ID, [{6: Logprob(-0.2, 1)}], is_final=True)
        )
        assert res_fixed.outputs[0].token_ids == [5, 6]
        assert res_fixed.outputs[0].logprobs == [
            {5: Logprob(-0.1, 1)},
            {6: Logprob(-0.2, 1)},
        ]

    # Matches C++ checkBeamWidthArray even when use_beam_search=False: tokens, logprobs,
    # and streaming detokenization all use cumulative replacement consistently on beam swap.
    from tensorrt_llm.llmapi.engine_client.result import DetokenizedGenerationResultBase

    class _FakeTokenizer:
        def decode(self, token_ids: list[int], **_kwargs: object) -> str:
            return ",".join(str(t) for t in token_ids)

        def decode_incrementally(self, token_ids: list[int], prev_text: str, states: object, **_kw):
            raise AssertionError("cumulative mode must decode full sequence, not incrementally")

    non_beam_wide = SamplingParams(
        max_tokens=8, n=1, best_of=1, use_beam_search=False, beam_width_array=[1, 2], logprobs=0
    )
    res_nb = DetokenizedGenerationResultBase(
        id=3, sampling_params=non_beam_wide, tokenizer=_FakeTokenizer(), streaming=True
    )
    assert res_nb._logprobs_reported_cumulatively is True
    res_nb._handle_response(_response([5, 6], FinishReason.NOT_FINISHED, lp1, is_final=False))
    assert res_nb.outputs[0].text == "5,6"
    res_nb._handle_response(_response([5, 7, 8], FinishReason.END_ID, lp2, is_final=True))
    assert res_nb.outputs[0].token_ids == [5, 7, 8]
    assert res_nb.outputs[0].token_ids_diff == [7, 8]
    assert res_nb.outputs[0].logprobs == lp2
    assert res_nb.outputs[0].logprobs_diff == lp2[1:]
    assert res_nb.outputs[0].text == "5,7,8"

    # Forced decoder prefix (e.g. BART/mBART) with use_beam_search=False & beam_width_array=[1,2].
    non_beam_prefix = SamplingParams(
        max_tokens=8, n=1, best_of=1, use_beam_search=False, beam_width_array=[1, 2], logprobs=0
    )
    non_beam_prefix._decoder_output_token_prefix = (FORCED_BOS,)
    res_nb_prefix = GenerationResultBase(id=4, sampling_params=non_beam_prefix)
    res_nb_prefix._streaming = True
    res_nb_prefix._handle_response(
        _response([5], FinishReason.END_ID, [{5: Logprob(-0.2, 1)}], is_final=True)
    )
    assert res_nb_prefix.outputs[0].token_ids == [FORCED_BOS, 5]
    assert len(res_nb_prefix.outputs[0].logprobs) == 2
    assert res_nb_prefix.outputs[0].logprobs[0][FORCED_BOS].logprob == 0.0
    assert res_nb_prefix.outputs[0].logprobs[1] == {5: Logprob(-0.2, 1)}
