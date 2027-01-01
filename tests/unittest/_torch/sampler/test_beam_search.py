# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

__extra_import_path__ = ["../disaggregation"]

import dataclasses
import functools
import gc
import os
import pathlib as _pl
import pickle
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from threading import Event
from typing import Any, Callable, cast
from unittest.mock import Mock, patch

import pytest
import torch
from coordinator_harness import CoordinatorHarness
from test_beam_search_util import (BeamSearchTestOutput, DummyConfig,
                                   DummyConfigLoader, DummyWeightLoader,
                                   get_expected_outputs)
from utils.util import assert_no_cuda_sync

from tensorrt_llm import LLM, DisaggregatedParams, SamplingParams, TorchLlmArgs
from tensorrt_llm._torch.host_completion import synchronize_stream
from tensorrt_llm._torch.models.checkpoints import HfCheckpointLoader
from tensorrt_llm._torch.pyexecutor import py_executor
from tensorrt_llm._torch.pyexecutor.llm_request import (LlmRequest,
                                                        LlmRequestState,
                                                        LlmRequestType,
                                                        SamplingConfig)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.sampler import (BeamHistory,
                                                    SampleStateTorch,
                                                    TorchSampler)
from tensorrt_llm._torch.pyexecutor.sampler.beam_search import (
    BEAM_SEARCH_PAD_TOKEN, BeamSearchEarlyStop, BeamSearchHandler,
    BeamSearchMetadata, BeamSearchParams, BeamSearchStep, BeamSearchStore,
    CBAGroupHost, CBAState, _assemble_final_beams, _gather_beam_path,
    _prepare_beam_history_cba, beam_search_sampling_batch_cba, finalize_beam)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.bindings.internal.batch_manager import \
    LlmRequest as CppLlmRequest
from tensorrt_llm.executor import RequestError
from tensorrt_llm.llmapi import (CacheTransceiverConfig, CudaGraphConfig,
                                 KvCacheConfig)
from tensorrt_llm.llmapi.engine_client.result import (CompletionOutput,
                                                      GenerationResult)
from tensorrt_llm.sampling_params import LogitsProcessor


def make_beam_request(beam_width_array: list[int] | None,
                      max_beam_width: int = 4) -> LlmRequest:
    """A beam-search request carrying ``beam_width_array`` (VBWS)."""
    sampling_params = SamplingParams(
        n=max_beam_width,
        best_of=max_beam_width,
        use_beam_search=True,
        beam_width_array=beam_width_array,
    )
    return LlmRequest(
        request_id=0,
        seq_slot=0,
        max_new_tokens=16,
        input_tokens=[1, 2, 3],
        end_id=-1,
        sampling_config=SamplingConfig(sampling_params._get_sampling_config()),
        is_streaming=False,
    )


def set_beam_iteration(request: LlmRequest, iteration: int) -> None:
    """Hold both decoding counters at ``iteration``.

    The Python width schedule is indexed with ``py_decoding_iter`` and the C++
    binding with ``decoding_iter``; ``_handle_responses`` copies the former into
    the latter once a step's responses are handled, which is the state every
    non-overlap step is in. Tests that walk the schedule set both, so they
    exercise the same iteration on either side -- see
    test_vbws_width_follows_python_iter_when_response_handling_lags for the
    overlap case, where the two differ.
    """
    request.py_decoding_iter = iteration
    request.decoding_iter = iteration


@pytest.fixture(scope="module")
def input_prompts():
    return [[1, 2, 3], [4, 5, 6], [7, 8, 9]]


@pytest.fixture(scope="module")
def fixed_params():
    return {"max_tokens": 8, "max_beam_width": 2}


@pytest.fixture(scope="module")
def model_kwargs(fixed_params) -> dict[str, Any]:

    assert fixed_params[
        "max_beam_width"] == 2, "This test only works for a beam width of 2"
    return dict(
        model=_pl.Path("dummy_path"),
        checkpoint_loader=HfCheckpointLoader(
            weight_loader=DummyWeightLoader(),
            config_loader=DummyConfigLoader(),
        ),
    )


@pytest.fixture(
    scope="module",
    params=[(True, False), (True, True), (False, True)],
    ids=[
        "single_process-eager", "single_process-graph_overlap",
        "multi_process-graph_overlap"
    ],
)
def execution_mode(request: pytest.FixtureRequest) -> tuple[bool, bool]:
    return cast(tuple[bool, bool], request.param)


@pytest.fixture(scope="module")
def with_cuda_graph_and_overlap(execution_mode: tuple[bool, bool]) -> bool:
    return execution_mode[1]


def _build_llm(fixed_params, input_prompts, llm_kwargs: dict[str, Any]):
    llm_kwargs = llm_kwargs.copy()
    kv_cache_config = llm_kwargs.pop(
        "kv_cache_config",
        KvCacheConfig(
            max_tokens=10000,  # pyright: ignore
        ),
    )
    if "max_batch_size" not in llm_kwargs:
        llm_kwargs = llm_kwargs | dict(
            max_batch_size=fixed_params["max_beam_width"] * len(
                input_prompts
            ),  # use small batch size to prevent large buffers from possibly hiding wrong data accesses.
        )
    return LLM(
        **llm_kwargs,
        kv_cache_config=kv_cache_config,
        max_seq_len=32,
        max_beam_width=fixed_params["max_beam_width"],
    )


@contextmanager
def _single_process_context():
    os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"] = "1"
    try:
        yield
    finally:
        del os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"]


# NB: It is important that all tests instantiating 'LLM' with
#     TLLM_WORKER_USE_SINGLE_PROCESS=1 (i.e., single_process=True below)
#     use this fixture. Otherwise, more than one such 'LLM' object
#     could be alive at any given point in time and this has been
#     found to result in corruption of the cache_indirection tensors.
@pytest.fixture(scope="module")
def llm(fixed_params, input_prompts, model_kwargs, single_process: bool,
        with_cuda_graph_and_overlap: bool, request: pytest.FixtureRequest):
    check_no_sync = single_process  # single_process only used for sync check

    gc.collect(
        2)  # force destruction of any other LLM instances (cf. comment above)
    with _single_process_context() if single_process else nullcontext():
        llm_kwargs: dict[
            str,
            Any] = deepcopy(  # LLM.shutdown resets checkpoint_loader.config_loader
                model_kwargs)
        if not with_cuda_graph_and_overlap:
            llm_kwargs |= dict(
                disable_overlap_scheduler=True,
                cuda_graph_config=None,
            )
        else:
            llm_kwargs |= dict(
                disable_overlap_scheduler=False,
                cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 2, 4, 8],
                                                  enable_padding=True),
            )
        width_profile = getattr(request, "param", "default")
        if width_profile != "default":
            assert not with_cuda_graph_and_overlap
            assert single_process
            assert width_profile in ("width_four_eager", "width_four_overlap")
            llm_kwargs.update(
                max_beam_width=4,
                max_batch_size=4,
                max_seq_len=64,
                kv_cache_config=KvCacheConfig(max_tokens=10000),
                disable_overlap_scheduler=width_profile == "width_four_eager",
                cuda_graph_config=None,
            )
            llm = LLM(**llm_kwargs)
        else:
            llm = _build_llm(
                fixed_params,
                input_prompts,
                llm_kwargs=llm_kwargs,
            )
    with llm:
        yield llm


def check_generation_logits(beam: CompletionOutput,
                            sampling_params: SamplingParams,
                            valid_tokens: int | None) -> None:
    """Check if the generation logits have the correct shape"""
    if sampling_params.return_generation_logits:
        gen_logits = beam.generation_logits
        # Fall back to this beam's own length rather than max_tokens: under
        # early_stopping=1 (the default, HF's `True`) the request stops once
        # best_of candidates are complete, so a beam that never hit a stop
        # token can be shorter than max_tokens.
        assert beam.token_ids is not None
        generated_tokens = (valid_tokens if valid_tokens is not None else len(
            beam.token_ids))
        assert gen_logits is not None, "generation logits should not be None"
        assert gen_logits.ndim == 2, f"generation logits should have 2 dimensions, but got {gen_logits.ndim}"
        assert gen_logits.shape[
            0] == generated_tokens, f"expected {generated_tokens} generation logits, but got {gen_logits.shape[0]}"
    else:
        assert beam.generation_logits is None, "generation logits should be None"


def check_logprobs(beam: CompletionOutput, sampling_params: SamplingParams,
                   valid_tokens: int | None) -> None:
    """Check if the logprobs have the correct shape"""
    assert beam.logprobs is not None
    if sampling_params.logprobs is not None:
        # Fall back to this beam's own length rather than max_tokens: under
        # early_stopping=1 (the default, HF's `True`) the request stops once
        # best_of candidates are complete, so a beam that never hit a stop
        # token can be shorter than max_tokens.
        assert beam.token_ids is not None
        generated_tokens = (valid_tokens if valid_tokens is not None else len(
            beam.token_ids))
        assert len(
            beam.logprobs
        ) == generated_tokens, f"expected {generated_tokens} logprobs, but got {len(beam.logprobs)}"
        log_sum = 0.0
        for logprob_dict in (beam.logprobs):
            assert isinstance(logprob_dict, dict)
            for logprob_value in logprob_dict.values():
                log_sum += logprob_value.logprob
        assert log_sum == beam.cumulative_logprob, f"expected {beam.cumulative_logprob} logprob, but got {log_sum}"
    else:
        assert len(beam.logprobs) == 0, "logprobs should be empty"


def check_cache_indirection(beam: CompletionOutput,
                            sampling_params: SamplingParams,
                            reference_cache_indirection: torch.Tensor,
                            prompt_length: int, beam_idx: int,
                            valid_tokens: int | None) -> None:
    """Check if the cache indirection seen by the model is the same as the expected cache indirection"""
    assert beam.additional_generation_outputs is not None
    cache_indirection = beam.additional_generation_outputs["cache_indirection"]
    assert cache_indirection is not None, "cache indirection should not be None"
    assert cache_indirection.shape[
        1] == sampling_params.best_of, f"expected {sampling_params.best_of} entries in dim 1 of cache indirection, but got {cache_indirection.shape[1]}"

    # Fall back to what this beam actually produced rather than max_tokens: with
    # early_stopping=1 (the default, HF's `True`) the request stops as soon as
    # best_of finished candidates exist, so a beam that never hit a stop token
    # can still be shorter than max_tokens.
    assert beam.token_ids is not None
    num_generated_tokens = (valid_tokens if valid_tokens is not None else len(
        beam.token_ids))
    # We return the cache indirection before the sampling step, therefore cache indirection does not reflect changes during the sampling of the last token
    num_valid_cache_indirection = num_generated_tokens - 1

    # check if the cache indirection is correct for the given deterministic input prompt
    # Check only the last cache indirection
    last_cache_indirection = cache_indirection[num_valid_cache_indirection,
                                               beam_idx]

    assert all(last_cache_indirection[:prompt_length] ==
               0), "prompt tokens should have a cache indirection of 0"
    # remove the prompt tokens from the cache indirection and check if the remaining cache indirection is correct
    valid_cache_indirection = last_cache_indirection[
        prompt_length:prompt_length + num_valid_cache_indirection]
    assert all(
        valid_cache_indirection == reference_cache_indirection[
            beam_idx, :num_valid_cache_indirection]
    ), f"expected {reference_cache_indirection[beam_idx, :num_valid_cache_indirection].tolist()} cache indirection, but got {valid_cache_indirection.tolist()}"


def validate_output_beam(beam_output: CompletionOutput,
                         expected_outputs: BeamSearchTestOutput,
                         sampling_params: SamplingParams, prompt_length: int,
                         beam_idx: int) -> None:
    """Perform several checks on the output of a single beam"""

    valid_tokens = None
    if sampling_params.stop_token_ids is not None and sampling_params.stop_token_ids[
            0] in (expected_output_token_ids :=
                   expected_outputs.outputs[beam_idx].tolist()):
        assert beam_output.finish_reason == "stop"
        valid_tokens = expected_output_token_ids.index(
            sampling_params.stop_token_ids[0]) + 1
    else:
        assert beam_output.finish_reason == "length"

    check_generation_logits(beam_output, sampling_params, valid_tokens)
    check_logprobs(beam_output, sampling_params, valid_tokens)
    check_cache_indirection(beam_output, sampling_params,
                            expected_outputs.cache_indirection, prompt_length,
                            beam_idx, valid_tokens)
    # Check output similarity

    assert valid_tokens is None or valid_tokens > 0
    # get_expected_outputs walks a fixed number of iterations; it has no notion
    # of the finished-candidate pool. Under early_stopping=1 the request stops
    # once best_of candidates are complete, so a beam that never hit a stop
    # token can end early. Compare the prefix it did produce -- a wrong beam
    # still diverges, only the unreached tail is dropped.
    assert beam_output.token_ids is not None
    num_valid = valid_tokens if valid_tokens is not None else len(
        beam_output.token_ids)
    expected_valid_token_ids = expected_outputs.outputs[
        beam_idx, :num_valid].tolist()
    assert beam_output.token_ids == expected_valid_token_ids, f"expected {expected_valid_token_ids} token ids, but got {beam_output.token_ids}"


def check_context_logits(output: GenerationResult,
                         sampling_params: SamplingParams):
    """Check if the context logits have the correct shape"""
    if sampling_params.return_context_logits:
        assert output.context_logits is not None, "context logits should not be None"
        assert len(output.prompt_token_ids) == output.context_logits.shape[
            0], f"expected {len(output.prompt_token_ids)} context logits, but got {output.context_logits.shape[0]}"
    else:
        assert output.context_logits is None, "context logits should be None"


@pytest.fixture(scope="module")
def single_process(execution_mode: tuple[bool, bool]) -> bool:
    return execution_mode[0]


def validate_output(output: GenerationResult, input_prompt: list[int],
                    sampling_params: SamplingParams) -> None:
    """Perform several checks on the output of a single prompt"""
    check_context_logits(output, sampling_params)

    # validate number of outputs equals beam width
    num_output_beams = sampling_params.n
    assert len(
        output.outputs
    ) == num_output_beams, f"expected {num_output_beams} outputs, but got {len(output.outputs)}"
    # check each beam
    expected_outputs = get_expected_outputs(
        input_prompt[-1], num_iterations=sampling_params.max_tokens)

    for beam_idx, beam_output in enumerate(output.outputs):
        validate_output_beam(beam_output, expected_outputs, sampling_params,
                             len(input_prompt), beam_idx)


def validate_outputs(llm: LLM, input_prompts: list[list[int]],
                     sampling_params: SamplingParams,
                     monkeypatch: pytest.MonkeyPatch,
                     check_no_sync: bool) -> None:
    """Generate outputs for a list of prompts and validate the outputs"""

    outputs = llm.generate(deepcopy(input_prompts),
                           sampling_params=deepcopy(sampling_params))

    if check_no_sync:
        del outputs  # treat previous .generate as warmup, ignore results

        with monkeypatch.context() as patcher:
            sample_async_orig = TorchSampler.sample_async
            update_requests_orig = TorchSampler.update_requests

            checked_sampling_batches: set[tuple[int, int]] = set()
            checked_updates: set[tuple[tuple[bool, tuple[int, ...]],
                                       ...]] = set()

            def _sample_async_hook(self, scheduled_requests: ScheduledRequests,
                                   *args, **kwargs):
                # Check context, decode, and each shrinking batch once per case.
                batch = (len(scheduled_requests.context_requests),
                         len(scheduled_requests.generation_requests))
                check = batch not in checked_sampling_batches
                with assert_no_cuda_sync() if check else nullcontext():
                    result = sample_async_orig(self, scheduled_requests, *args,
                                               **kwargs)
                checked_sampling_batches.add(batch)
                return result

            def _update_requests_hook(self, state: SampleStateTorch, *args,
                                      **kwargs):
                # Host finish reasons are readable only after sampling completes.
                sampler_event = state.sampler_event
                if sampler_event:
                    sampler_event.synchronize()

                if not state.requests:
                    return update_requests_orig(self, state, *args, **kwargs)

                assert state.host is not None
                finish_reasons = state.host.first_finish_reasons
                assert finish_reasons is not None and not finish_reasons.is_cuda
                # Include every beam's finish reason so partial completion and
                # finalization do not reuse an ordinary decode check.
                request_states = []
                for req in state.requests:
                    assert req.py_seq_slot is not None
                    request_states.append(
                        (req.py_decoding_iter == 0,
                         tuple(finish_reasons[req.py_seq_slot].tolist())))
                update = tuple(sorted(request_states))
                check = update not in checked_updates
                with assert_no_cuda_sync() if check else nullcontext():
                    state.sampler_event = None
                    try:
                        result = update_requests_orig(self, state, *args,
                                                      **kwargs)
                    finally:
                        state.sampler_event = sampler_event
                checked_updates.add(update)
                return result

            # Intercept sampler methods to check that they do not sync (requires
            # TLLM_WORKER_USE_SINGLE_PROCESS).
            patcher.setattr(TorchSampler, "sample_async", _sample_async_hook)
            patcher.setattr(TorchSampler, "update_requests",
                            _update_requests_hook)

            outputs = llm.generate(deepcopy(input_prompts),
                                   sampling_params=deepcopy(sampling_params))

            assert any(context > 0 for context, _ in checked_sampling_batches)
            assert any(generation > 0
                       for _, generation in checked_sampling_batches)
            assert any(
                any(reason != FinishReason.NOT_FINISHED.value
                    for reason in reasons) for update in checked_updates
                for _, reasons in update)

    num_prompts = len(input_prompts)
    assert isinstance(outputs, list)
    assert len(
        outputs
    ) == num_prompts, f"expected {num_prompts} outputs, but got {len(outputs)}"
    for output_idx, output in enumerate(outputs):
        validate_output(output, input_prompts[output_idx], sampling_params)


@pytest.mark.parametrize("llm", ["default"], indirect=True, scope="module")
@pytest.mark.parametrize("return_auxiliary_outputs", [False, True],
                         ids=["outputs_off", "outputs_on"])
@pytest.mark.parametrize(
    "num_output_beams,num_prompts,stop_token_ids",
    [(2, 1, None), (2, 3, [15]), (1, 3, [15])],
    ids=["basic_generation", "batched_stop", "best_output_only"],
)
@pytest.mark.threadleak(enabled=False)
def test_beam_search_e2e(
    return_auxiliary_outputs: bool,
    num_output_beams: int,
    num_prompts: int,
    stop_token_ids: list[int] | None,
    llm: LLM,
    fixed_params,
    input_prompts,
    single_process: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm_args = cast(TorchLlmArgs, llm.args)  # type: ignore[redundant-cast]

    # create sampling parameters
    # additional_model_outputs is used to gather the cache indirection from the model.
    sampling_params = SamplingParams(
        max_tokens=fixed_params["max_tokens"],
        n=num_output_beams,
        best_of=fixed_params["max_beam_width"],
        use_beam_search=True,
        return_context_logits=return_auxiliary_outputs,
        return_generation_logits=return_auxiliary_outputs,
        logprobs=return_auxiliary_outputs,
        end_id=-1,
        stop_token_ids=stop_token_ids,
        include_stop_str_in_output=True,
        additional_model_outputs=["cache_indirection"],
    )
    if (not single_process and num_prompts == 3 and num_output_beams == 2
            and not return_auxiliary_outputs):
        # The worker must report an admission error without poisoning the next
        # batch. The normal e2e request below also verifies recovery.
        invalid_params = SamplingParams(
            max_tokens=fixed_params["max_tokens"],
            n=1,
            best_of=fixed_params["max_beam_width"] + 1,
            use_beam_search=True,
            end_id=-1,
        )
        with pytest.raises(RequestError,
                           match="is not equal to max_beam_width"):
            llm.generate(deepcopy(input_prompts[:num_prompts]), invalid_params)

    validate_outputs(
        llm,
        input_prompts[:num_prompts],
        sampling_params,
        check_no_sync=single_process,
        monkeypatch=monkeypatch,
    )


class _HistoryCheckingProcessor(LogitsProcessor):
    """Steers a beam search from the histories it is given, and records them.

    Each row may only continue with three tokens derived from its own history,
    scored so that the ranking between beams changes from step to step and the
    search keeps reordering them. If a history were not a real hypothesis, a
    later step would show a token that its predecessor history never allowed.
    """

    def __init__(self, prompt_len: int, vocab_size: int):
        self.prompt_len = prompt_len
        self.vocab_size = vocab_size
        self.steps: list[list[list[int]]] = []

    def allowed(self, history: list[int]) -> dict[int, float]:
        seed = sum((i + 1) * t for i, t in enumerate(history)) + len(history)
        return {
            (seed * 7 + 13 * k + 1) % self.vocab_size: -float(
                (seed + k * 5) % 7)
            for k in range(3)
        }

    def __call__(self, req_id, logits, token_ids, stream_ptr, client_id):
        histories = [list(ids[self.prompt_len:]) for ids in token_ids]
        self.steps.append(histories)
        rows = logits.view(-1, logits.shape[-1])
        for row, history in zip(rows, histories):
            row.fill_(float("-inf"))
            for token, score in self.allowed(history).items():
                row[token] = score


@pytest.mark.parametrize(
    "execution_mode", [(True, False), (True, True)],
    indirect=True,
    scope="module",
    ids=["single_process-eager", "single_process-graph_overlap"])
@pytest.mark.parametrize("llm", ["default"], indirect=True, scope="module")
@pytest.mark.threadleak(enabled=False)
def test_logits_processor_sees_beam_hypotheses(
    llm: LLM,
    fixed_params,
    input_prompts,
    with_cuda_graph_and_overlap: bool,
) -> None:
    """Under beam search, logits processors get each live beam's real history.

    With the overlap scheduler the forward pass of a step is launched before
    the host has appended the previous step's tokens to the request, so the
    histories a processor sees trail the beams by one token. They are still
    each beam's own prefix, only one token shorter, and every token a beam
    ends up with was allowed by the history the processor had at the time.
    """
    lag = 1 if with_cuda_graph_and_overlap else 0
    max_tokens = fixed_params["max_tokens"]
    prompt = input_prompts[0]
    processor = _HistoryCheckingProcessor(len(prompt), DummyConfig().vocab_size)
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        n=fixed_params["max_beam_width"],
        best_of=fixed_params["max_beam_width"],
        use_beam_search=True,
        end_id=-1,
        logits_processor=processor,
    )

    output = llm.generate(prompt, sampling_params)
    assert not isinstance(output, list)

    def consistent(tokens: list[int]) -> bool:
        # Token j was chosen at the step whose processor saw the first j - lag
        # tokens of this hypothesis.
        return all(token in processor.allowed(tokens[:max(j - lag, 0)])
                   for j, token in enumerate(tokens))

    steps = processor.steps
    assert len(steps) == max_tokens
    for previous, current in zip(steps, steps[1:]):
        for history in current:
            assert not history or history[:-1] in previous, (
                f"{history} does not extend any of the previous step's {previous}"
            )
            assert consistent(history)
    final = []
    for beam in output.outputs:
        assert beam.token_ids is not None
        assert len(beam.token_ids) == max_tokens
        assert consistent(list(beam.token_ids))
        final.append(list(beam.token_ids)[:max_tokens - 1 - lag])
    # The last step's histories are the returned beams minus the token that
    # step chose, and minus one more under the overlap scheduler.
    assert sorted(final) == sorted(steps[-1])


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("beam_width_array", [None, [2, 3, 4]],
                         ids=["fixed", "widening"])
def test_beam_search_disagg_first_token_is_end_id(
    fixed_params,
    model_kwargs: dict[str, Any],
    beam_width_array: list[int] | None,
) -> None:
    """A context phase that finishes on its only token still hands off.

    This is the case the handoff is built around, and nothing else reaches it:
    an end candidate would normally be pooled and its beam slot refilled, and
    the request would be marked finished before it reaches the
    disagg-transmission state that builds ContextPhaseParams -- so the
    generation server would get no first_gen_tokens at all and never learn the
    beam finished. Context-only requests therefore run with their end id
    masked to the "no end token" sentinel, which keeps the token in its slot
    and keeps the request on the handoff path.

    Triggering it by prompt would be a lottery, and end_id cannot simply be
    left unset: these prompts are token ids and the LLM has no tokenizer, so
    an unset end_id raises. The end id is picked after the fact instead -- run
    once to see what the beams sample, then declare beam 0's token the end id
    and rerun, so the context step finishes on its first and only token.
    """
    if beam_width_array:
        fixed_params = fixed_params | {"max_beam_width": max(beam_width_array)}
    beam_width = fixed_params["max_beam_width"]
    base_params = SamplingParams(
        max_tokens=fixed_params["max_tokens"],
        n=beam_width,
        best_of=beam_width,
        use_beam_search=True,
        beam_width_array=beam_width_array,
        end_id=-1,
        include_stop_str_in_output=True,
    )

    disagg_kwargs = deepcopy(model_kwargs)
    disagg_kwargs |= dict(
        disable_overlap_scheduler=True,
        cuda_graph_config=None,
        kv_cache_config=KvCacheConfig(max_tokens=10000,
                                      enable_block_reuse=True,
                                      enable_partial_reuse=True,
                                      use_kv_cache_manager_v2=True),
        cache_transceiver_config=CacheTransceiverConfig(
            backend="NIXL",
            transceiver_runtime="PYTHON",
            kv_transfer_timeout_ms=1000,
            kv_transfer_sender_future_timeout_ms=1000,
        ),
    )

    prompts = [[1, 2, 3]]

    def _context_first_gen_tokens(llm, params: SamplingParams) -> list[int]:
        # Let the executor assign a fresh ID: the previous context response
        # can arrive while its KV transfer still owns the request's cache.
        outputs = llm.generate(
            deepcopy(prompts),
            sampling_params=deepcopy(params),
            disaggregated_params=[
                DisaggregatedParams(request_type="context_only")
            ],
            use_tqdm=False,
        )
        assert len(outputs) == len(prompts)
        ctx_params = outputs[0].disaggregated_params
        assert ctx_params is not None
        # None here means the context phase never reached the transmission
        # state, so ContextPhaseParams was never built -- the handoff, tokens
        # included, was dropped.
        assert ctx_params.first_gen_tokens is not None, (
            "context phase produced no first_gen_tokens")
        return list(ctx_params.first_gen_tokens)

    ctx_llm = _build_llm(fixed_params, prompts, disagg_kwargs)
    try:
        with ctx_llm:
            # Probe: no end id, so nothing can finish.
            baseline_tokens = _context_first_gen_tokens(ctx_llm, base_params)
            assert len(baseline_tokens) == beam_width

            end_id = baseline_tokens[0]
            end_id_params = deepcopy(base_params)
            end_id_params.end_id = end_id

            end_id_tokens = _context_first_gen_tokens(ctx_llm, end_id_params)

            # Beam 0's token is the end id and it is still in the handoff.
            # Were it pooled and the slot refilled, some other candidate would
            # be here instead; were the request marked finished, there would be
            # no handoff to read at all.
            assert len(end_id_tokens) == beam_width
            assert end_id_tokens[0] == end_id
            # Masking is per request, so the other beams are unaffected.
            assert end_id_tokens == baseline_tokens
    finally:
        ctx_llm.shutdown()


@pytest.mark.parametrize("beam_width", [10])
@pytest.mark.threadleak(enabled=False)
def test_beam_search_large_beam_width_regression(
    beam_width: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Fix https://nvbugs/6242591
    """
    num_prompts = 2
    input_prompts = [[1, 2, 3], [4, 5, 6]]
    vocab_size = DummyConfig().vocab_size
    # The dummy model pushes each beam towards (token + 3) mod vocab_size, so an
    # end id a few multiples of 3 ahead of the prompt is reachable and different
    # beams hit it at different steps -> exercises the finished-slot reuse path.
    end_id = 24

    checkpoint_loader = HfCheckpointLoader(
        weight_loader=DummyWeightLoader(),
        config_loader=DummyConfigLoader(),
    )

    gc.collect(2)  # force destruction of any other LLM instances
    with _single_process_context():
        llm = LLM(
            model=_pl.Path("dummy_path"),
            checkpoint_loader=checkpoint_loader,
            max_beam_width=beam_width,
            max_batch_size=beam_width * num_prompts,
            max_seq_len=64,
            kv_cache_config=KvCacheConfig(max_tokens=10000),
            disable_overlap_scheduler=True,
            cuda_graph_config=None,
        )
        with llm:
            sampling_params = SamplingParams(
                max_tokens=16,
                n=beam_width,
                best_of=beam_width,
                use_beam_search=True,
                beam_search_diversity_rate=0.5,
                early_stopping=1,
                length_penalty=0.5,
                end_id=end_id,
            )
            outputs = llm.generate(deepcopy(input_prompts),
                                   sampling_params=deepcopy(sampling_params))

    assert isinstance(outputs, list)
    assert len(outputs) == num_prompts
    for output in outputs:
        beams = output.outputs
        assert len(beams) == beam_width, (
            f"expected {beam_width} beams, but got {len(beams)}")
        beam_sequences = []
        for beam_idx, beam in enumerate(beams):
            token_ids = beam.token_ids
            assert token_ids is not None, f"beam {beam_idx} has no token_ids"
            assert len(token_ids) > 0, f"beam {beam_idx} is empty"
            assert all(0 <= t < vocab_size for t in token_ids), (
                f"beam {beam_idx} has out-of-vocab tokens: {token_ids}")
            beam_sequences.append(tuple(token_ids))
        # Beams must not all collapse to the same sequence: corrupted state
        # produced duplicated / garbled beams. With a non-zero diversity rate
        # the beams are expected to differ.
        assert len(set(beam_sequences)) > 1, (
            f"all {beam_width} beams are identical: {beam_sequences[0]}")


@pytest.mark.parametrize("execution_mode", [(True, False)],
                         indirect=True,
                         scope="module",
                         ids=["single_process"])
@pytest.mark.parametrize("llm", ["width_four_eager"],
                         indirect=True,
                         scope="module")
@pytest.mark.parametrize("beam_width_array", [[2, 3, 4], [4, 4, 4]],
                         ids=["widening", "constant"])
@pytest.mark.threadleak(enabled=False)
def test_beam_search_vbws_e2e(beam_width_array: list[int], llm: LLM,
                              monkeypatch: pytest.MonkeyPatch) -> None:
    """Variable-Beam-Width-Search through the full engine path.

    Drives beam_width_array end to end (scheduler -> ModelEngine ->
    TorchSampler), which the operator-level tests cannot cover: the width
    comes from get_beam_width_by_iter(), and that only advances with the
    real decoding loop.

    NB: single request on purpose. ModelEngine requires every generation
    request in a batch to report the same per-iteration beam width, and
    beam_width_array is indexed by each request's own decoding_iter, so
    several requests admitted at different times would desynchronize and
    abort the batch (TRTLLM-14792).
    """
    max_beam_width = 4
    input_prompts = [[1, 2, 3]]
    vocab_size = DummyConfig().vocab_size
    # Decode well past the end of beam_width_array, so the width has to hold at
    # its last entry for most of the run: that clamp is the interesting part,
    # since getting it wrong reads past the array.
    #
    # NB: running beyond the array used to hang here. Both getBeamWidthByIter
    # implementations clamp the iteration index, but the C++ one used the
    # global kMaxBeamWidthArrayLength instead of the array's own length and
    # returned an out-of-bounds width once decoding outran the array. The C++
    # micro-batch scheduler reads that width, so the request was never admitted
    # into the generation batch again and decoding stalled forever. Exercising
    # the clamp therefore requires the C++ fix in llmRequest.cpp -- against an
    # older libtensorrt_llm.so this test hangs rather than fails.
    max_tokens = 12

    # Record the width the engine actually uses at each decoding iteration.
    # Asserting only on the outputs cannot distinguish a request that really
    # walked [2, 3, 4] from one that ran at a constant width the whole time,
    # so wrap the accessor every consumer (scheduler, ModelEngine, sampler)
    # goes through and keep the current-iteration widths it hands out.
    observed_widths: dict[int, int] = {}
    unwrapped_get_beam_width_by_iter = LlmRequest.get_beam_width_by_iter

    def recording_get_beam_width_by_iter(self: LlmRequest,
                                         for_next_iteration: bool = False
                                         ) -> int:
        width = unwrapped_get_beam_width_by_iter(self, for_next_iteration)
        if not for_next_iteration:
            # decoding_iter is 1-based once decoding starts; several callers
            # ask per step, so keep the first answer for each iteration.
            observed_widths.setdefault(self.decoding_iter, width)
        return width

    monkeypatch.setattr(LlmRequest, "get_beam_width_by_iter",
                        recording_get_beam_width_by_iter)

    # Inspect the requests right after every update_requests(): the sampling
    # op pads its output row out to the store's beam width, and appending
    # those columns would put BEAM_SEARCH_PAD_TOKEN into the request's token
    # history. Checking only the final outputs cannot see it, because
    # finalization rewrites every beam from the corrected paths -- but the
    # padded history is visible to streaming consumers and to anything reading
    # get_tokens() mid-flight.
    padded_histories: list[tuple[int, int, list[int]]] = []
    unwrapped_update_requests = TorchSampler.update_requests

    def recording_update_requests(self: TorchSampler, state, *args, **kwargs):
        result = unwrapped_update_requests(self, state, *args, **kwargs)
        for req in state.requests:
            if req.py_beam_width <= 1:
                continue
            for beam_idx in range(req.py_beam_width):
                tokens = list(req.get_tokens(beam_idx))
                if BEAM_SEARCH_PAD_TOKEN in tokens:
                    padded_histories.append(
                        (req.py_decoding_iter, beam_idx, tokens))
        return result

    monkeypatch.setattr(TorchSampler, "update_requests",
                        recording_update_requests)

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        n=max_beam_width,
        best_of=max_beam_width,
        use_beam_search=True,
        beam_width_array=beam_width_array,
        end_id=-1,
    )
    outputs = llm.generate(deepcopy(input_prompts),
                           sampling_params=deepcopy(sampling_params))

    assert isinstance(outputs, list)
    assert len(outputs) == len(input_prompts)
    beams = outputs[0].outputs
    assert len(beams) == max_beam_width, (
        f"expected {max_beam_width} beams, but got {len(beams)}")
    for beam_idx, beam in enumerate(beams):
        token_ids = beam.token_ids
        assert token_ids is not None, f"beam {beam_idx} has no token_ids"
        assert len(token_ids) > 0, f"beam {beam_idx} is empty"
        assert all(0 <= t < vocab_size for t in token_ids), (
            f"beam {beam_idx} has out-of-vocab tokens: {token_ids}")

    # The width must actually vary along beam_width_array and then hold at its
    # last entry, rather than staying constant: decoding iteration i (1-based)
    # uses beam_width_array[i - 1], clamped to the final entry once decoding
    # outruns the array.
    decoding_iters = sorted(it for it in observed_widths if it >= 1)
    assert decoding_iters, (
        f"no decoding iterations recorded: {observed_widths}")
    actual = [observed_widths[it] for it in decoding_iters]
    expected = [
        beam_width_array[min(it, len(beam_width_array)) - 1]
        for it in decoding_iters
    ]
    assert actual == expected, (
        f"beam width per decoding iteration {decoding_iters} was {actual}, "
        f"expected {expected} from beam_width_array={beam_width_array}")
    # Guard against the whole run happening at a single width, which the
    # per-iteration comparison above would still accept if the engine only
    # ever reported one iteration.
    assert set(actual) == set(beam_width_array), (
        f"expected every width in {beam_width_array} to be exercised, "
        f"but only saw {sorted(set(actual))}")

    # No step may leave the padding sentinel in a request's token history.
    assert not padded_histories, (
        "BEAM_SEARCH_PAD_TOKEN leaked into the request token history; "
        "update_requests() must append only the beams the step produced, not "
        f"the full store width. First offenders: {padded_histories[:3]}")


@pytest.mark.parametrize("execution_mode", [(True, False)],
                         indirect=True,
                         scope="module",
                         ids=["single_process"])
@pytest.mark.parametrize("llm", ["width_four_eager"],
                         indirect=True,
                         scope="module")
class TestParameterValidation:
    """Ensure that unsupported request parameters do not crash/hang the engine."""

    @pytest.fixture(scope="module")
    @staticmethod
    def validation_params() -> dict[str, int]:
        return {"max_tokens": 8, "max_beam_width": 4}

    def _check_engine_responds(self, llm: LLM, input_prompts: list[list[int]],
                               validation_params: dict[str, Any], *,
                               early_stopping: int) -> None:
        outputs = llm.generate(input_prompts,
                               sampling_params=SamplingParams(
                                   max_tokens=validation_params["max_tokens"],
                                   n=1,
                                   best_of=validation_params["max_beam_width"],
                                   use_beam_search=True,
                                   early_stopping=early_stopping,
                                   end_id=-1,
                               ))
        assert isinstance(outputs, list)
        assert len(outputs) == len(input_prompts)
        for output in outputs:
            assert len(output.outputs) == 1
            tokens = output.outputs[0].token_ids
            assert tokens is not None and len(
                tokens) == validation_params["max_tokens"]

    @pytest.mark.timeout(120)
    @pytest.mark.threadleak(enabled=False)
    def test_invalid_beam_width_recovers_with_early_stopping(
        self,
        llm: LLM,
        input_prompts: list[list[int]],
        validation_params: dict[str, Any],
    ) -> None:
        """Reject invalid widths, then accept both exhaustive stopping modes."""
        assert validation_params["max_beam_width"] > 2

        # A beam width above max_beam_width is rejected: buffers are only
        # allocated up to max_beam_width.
        with pytest.raises(RequestError,
                           match=".*is not equal to max_beam_width.*"):
            _ = llm.generate(input_prompts,
                             sampling_params=SamplingParams(
                                 max_tokens=validation_params["max_tokens"],
                                 n=validation_params["max_beam_width"] + 1,
                                 best_of=validation_params["max_beam_width"] +
                                 1,
                                 use_beam_search=True,
                                 end_id=-1,
                             ))
        self._check_engine_responds(llm,
                                    input_prompts,
                                    validation_params,
                                    early_stopping=0)

        # A beam width below max_beam_width is rejected as well. TorchSampler
        # can sample it, but the attention metadata is stamped with
        # max_beam_width while the generation rows are laid out at the
        # per-request width, and the scheduler cannot keep widths from mixing
        # within a batch; see TRTLLM-14792.
        with pytest.raises(RequestError,
                           match=".*is not equal to max_beam_width.*"):
            _ = llm.generate(input_prompts,
                             sampling_params=SamplingParams(
                                 max_tokens=validation_params["max_tokens"],
                                 n=2,
                                 best_of=2,
                                 use_beam_search=True,
                                 end_id=-1,
                             ))
        self._check_engine_responds(llm,
                                    input_prompts,
                                    validation_params,
                                    early_stopping=2)

    @pytest.mark.timeout(120)
    @pytest.mark.threadleak(enabled=False)
    def test_logprobs_torch_sampler(
        self,
        llm: LLM,
        input_prompts: list[list[int]],
        validation_params: dict[str, Any],
    ) -> None:

        with pytest.raises(
                RequestError,
                match=
                ".*Beam search only supports returning the sampled logprob per token.*"
        ):
            _ = llm.generate(input_prompts,
                             sampling_params=SamplingParams(
                                 max_tokens=validation_params["max_tokens"],
                                 n=1,
                                 best_of=validation_params["max_beam_width"],
                                 use_beam_search=True,
                                 end_id=-1,
                                 logprobs=1,
                             ))

        with pytest.raises(
                RequestError,
                match=
                ".*Beam search does not support returning multiple logprobs per request.*"
        ):
            _ = llm.generate(input_prompts,
                             sampling_params=SamplingParams(
                                 max_tokens=validation_params["max_tokens"],
                                 n=1,
                                 best_of=validation_params["max_beam_width"],
                                 use_beam_search=True,
                                 end_id=-1,
                                 logprobs=2,
                             ))

        outputs = llm.generate(input_prompts,
                               sampling_params=SamplingParams(
                                   max_tokens=validation_params["max_tokens"],
                                   n=1,
                                   best_of=validation_params["max_beam_width"],
                                   use_beam_search=True,
                                   end_id=-1,
                                   logprobs=0,
                               ))

        assert len(outputs) == len(input_prompts)
        for output in outputs:
            assert len(output.outputs) == 1
            beam = output.outputs[0]
            assert beam.token_ids is not None
            assert len(beam.token_ids) == validation_params["max_tokens"]
            assert beam.logprobs is not None
            assert len(beam.logprobs) == len(beam.token_ids)
            for token, logprobs in zip(beam.token_ids,
                                       beam.logprobs,
                                       strict=True):
                assert set(logprobs) == {token}


@pytest.mark.parametrize("execution_mode", [(True, False)],
                         indirect=True,
                         scope="module",
                         ids=["single_process"])
@pytest.mark.parametrize("llm", ["width_four_eager", "width_four_overlap"],
                         indirect=True,
                         scope="module")
@pytest.mark.threadleak(enabled=False)
def test_beam_search_vbws_widening_terminal_step(
        llm: LLM, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run that ends on a widening step returns every beam it produced.

    max_tokens == len(beam_width_array) makes the last step the widening one
    (3 -> 4 here), which is the case the longer runs in
    test_beam_search_vbws_e2e do not reach: they decode past the end of the
    array, so their last step holds the final width.

    Two defects used to drop the beams that step added, either of which leaves
    the trailing output beams padded and shows up as empty token_ids:

    * the overlap scheduler advances py_decoding_iter in the sampler and only
      syncs decoding_iter later while handling responses, so a width schedule
      read from the lagging counter repeats a width and the run goes
      1 -> 2, 2 -> 2, 2 -> 3 instead of 1 -> 2, 2 -> 3, 3 -> 4;
    * CBA finalization sliced the last step's snapshot with that step's input
      width, collecting 3 of the 4 beams it produced
      (test_cba_finalize_collects_beams_a_widening_step_produced).

    The non-overlap run is the control: there the two counters stay in sync, so
    it passes with or without the width-tracking correction and separates a
    scheduling-lag failure from a finalization one.
    """
    max_beam_width = 4
    beam_width_array = [2, 3, 4]
    # End exactly on the widening step rather than past the array.
    max_tokens = len(beam_width_array)
    input_prompts = [[1, 2, 3]]

    # Record the width each step produces. Keyed by py_decoding_iter, the
    # counter the sampler advances, so the schedule is visible per step even
    # when decoding_iter lags behind it.
    observed_out_widths: dict[int, int] = {}
    unwrapped_get_beam_width_by_iter = LlmRequest.get_beam_width_by_iter

    def recording_get_beam_width_by_iter(self: LlmRequest,
                                         for_next_iteration: bool = False
                                         ) -> int:
        width = unwrapped_get_beam_width_by_iter(self, for_next_iteration)
        # Warmup and CUDA-graph dummies carry no schedule and answer with the
        # engine's beam width, which is not a step this run took.
        if (for_next_iteration and not self.is_dummy
                and self.sampling_config.beam_width_array):
            observed_out_widths.setdefault(self.py_decoding_iter, width)
        return width

    monkeypatch.setattr(LlmRequest, "get_beam_width_by_iter",
                        recording_get_beam_width_by_iter)

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        n=max_beam_width,
        best_of=max_beam_width,
        use_beam_search=True,
        beam_width_array=beam_width_array,
        end_id=-1,
    )
    outputs = llm.generate(deepcopy(input_prompts),
                           sampling_params=deepcopy(sampling_params))

    # Every step must widen as scheduled; a lagging counter repeats a width.
    steps = sorted(observed_out_widths)
    assert [observed_out_widths[it] for it in steps] == beam_width_array, (
        f"produced width per decoding iteration {steps} was "
        f"{[observed_out_widths[it] for it in steps]}, expected "
        f"{beam_width_array}")

    assert isinstance(outputs, list)
    assert len(outputs) == len(input_prompts)
    beams = outputs[0].outputs
    assert len(beams) == max_beam_width, (
        f"expected {max_beam_width} beams, but got {len(beams)}")
    for beam_idx, beam in enumerate(beams):
        token_ids = beam.token_ids
        assert token_ids is not None, f"beam {beam_idx} has no token_ids"
        # The final step produced max_beam_width beams, so all of them are
        # real: a shorter history means finalize dropped the beams it added,
        # and an empty one is what the reporter of #19337 observed.
        assert len(token_ids) == max_tokens, (
            f"beam {beam_idx} holds {len(token_ids)} tokens, expected "
            f"{max_tokens}: {token_ids}")


@pytest.mark.parametrize("execution_mode", [(True, False)],
                         indirect=True,
                         scope="module",
                         ids=["single_process"])
@pytest.mark.parametrize("llm", ["width_four_eager"],
                         indirect=True,
                         scope="module")
@pytest.mark.threadleak(enabled=False)
def test_beam_search_finish_on_first_step_returns_every_beam(llm: LLM) -> None:
    """A run that ends on its context step still returns every beam.

    Finalization collects the beams the step produced, and a context step
    produces beam_width of them from a single input row. Reading the width that
    entered the step instead kept beam 0 and padded the rest, so max_tokens=1
    at beam_width=4 returned one sequence and three empty ones -- the same
    defect test_beam_search_vbws_widening_terminal_step covers at the other end
    of the width range, and one that fixed-width requests hit too.
    """
    max_beam_width = 4
    input_prompts = [[1, 2, 3]]

    sampling_params = SamplingParams(
        max_tokens=1,
        n=max_beam_width,
        best_of=max_beam_width,
        use_beam_search=True,
        end_id=-1,
    )
    outputs = llm.generate(deepcopy(input_prompts),
                           sampling_params=deepcopy(sampling_params))

    assert isinstance(outputs, list)
    beams = outputs[0].outputs
    assert len(beams) == max_beam_width, (
        f"expected {max_beam_width} beams, but got {len(beams)}")
    sequences = []
    for beam_idx, beam in enumerate(beams):
        token_ids = beam.token_ids
        assert token_ids is not None, f"beam {beam_idx} has no token_ids"
        assert len(token_ids) == 1, (
            f"beam {beam_idx} holds {len(token_ids)} tokens, expected 1: "
            f"{token_ids}")
        sequences.append(tuple(token_ids))
    # The beams are the step's own top-k candidates, so they differ: identical
    # rows would mean the same path was read beam_width times.
    assert len(set(sequences)) == max_beam_width


###########################################################################
# Unit tests
###########################################################################


@pytest.fixture(autouse=True)
def _raise_dynamo_recompile_limit(monkeypatch,
                                  request: pytest.FixtureRequest) -> None:
    """Keep the whole module clear of Dynamo's per-code-object recompile cap.

    Nearly every test here builds a fresh engine or a fresh set of CBA tensors
    in this same process, and the CBA step is compiled with fullgraph=True.
    Dynamo counts recompiles per code object across the entire process, so the
    default cap is exhausted partway through the file and every later case
    fails to compile -- a hard failure under fullgraph, not a fallback. Each
    of those tests passes when run alone.

    The cap guards against runaway recompilation; it is not a correctness
    property, so raising it for the module is safe.
    """
    if request.node.get_closest_marker("cpu_only") is not None:
        return
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit",
                        max(256, torch._dynamo.config.recompile_limit))


def _kernel_test(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a beam-search kernel unit test as CUDA-only and run its body with
    the default device set to CUDA, so the tensors it builds land on GPU (the
    kernels dispatch top-k through flashinfer's CUDA kernel on wide rows)."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with torch.device("cuda"):
            return fn(*args, **kwargs)

    # functools.wraps is untyped, so `wrapper` decays to Any; name the type
    # again on the way out to satisfy the declared return.
    typed_wrapper: Callable[..., Any] = wrapper
    return typed_wrapper


class GeneralTestParams:
    # Test Parameters for the update_beam_history and finish_beams tests
    beam_width = 3
    max_beam_width = 4
    max_batch_size = 5
    max_seq_len = 123
    input_tokens = [20, 21, 22, 23, 24]
    prompt_len = len(input_tokens)
    num_generated_tokens = 5
    seq_len = prompt_len + num_generated_tokens
    num_logprobs = 0
    seq_slot = 4
    end_id = 99
    batch_size = 2
    vocab_size = 100


_CBA_NEG_INF = float("-inf")


def _with_cba(meta: BeamSearchMetadata,
              *,
              max_batch_size: int,
              beam_width: int,
              width: int,
              end_id: int = -1,
              prompt_len: int = 0) -> BeamSearchMetadata:
    """Attach a neutral candidate-beams-array state to a metadata object.

    Every beam-search step runs on ``beam_search_sampling_batch_cba``, which
    needs the pool. Tests that exercise the step's ranking want a pool that
    starts empty and never wins: all-``-inf`` normalized scores mean no pool
    entry can outrank a live beam, so what is observed is the selection the
    live beams produce.
    """
    return dataclasses.replace(meta,
                               cba=CBAState(
                                   end_ids=torch.full((max_batch_size, ),
                                                      end_id,
                                                      dtype=torch.int32),
                                   prompt_lens=torch.full((max_batch_size, ),
                                                          prompt_len,
                                                          dtype=torch.int32),
                                   original_tokens=torch.zeros(
                                       (max_batch_size, beam_width, width),
                                       dtype=torch.int32),
                                   cba_tokens=torch.full(
                                       (max_batch_size, beam_width, width),
                                       BEAM_SEARCH_PAD_TOKEN,
                                       dtype=torch.int32),
                                   cba_cum_log_probs=torch.zeros(
                                       (max_batch_size, beam_width),
                                       dtype=torch.float32),
                                   cba_normed_scores=torch.full(
                                       (max_batch_size, beam_width),
                                       _CBA_NEG_INF,
                                       dtype=torch.float32),
                                   cba_lengths=torch.zeros(
                                       (max_batch_size, beam_width),
                                       dtype=torch.int32),
                                   batch_dones=torch.zeros((max_batch_size, ),
                                                           dtype=torch.bool),
                                   cba_caps=torch.full((max_batch_size, ),
                                                       beam_width,
                                                       dtype=torch.int32),
                                   original_log_probs=torch.zeros(
                                       (max_batch_size, beam_width, width),
                                       dtype=torch.float32),
                                   cba_log_probs=torch.zeros(
                                       (max_batch_size, beam_width, width),
                                       dtype=torch.float32),
                                   max_seq_len=width,
                               ))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_beam_topk_flashinfer_parity() -> None:
    """_beam_topk's flashinfer path (rows wider than the 10k crossover) must
    match torch.topk on beam-search-shaped inputs, including -inf-dominated rows
    (finished beams)."""
    from tensorrt_llm._torch.pyexecutor.sampler.beam_search import _beam_topk

    torch.manual_seed(11)
    bs, bw, vocab, k = 8, 4, 152064, 4
    logprobs = -torch.rand((bs * bw, vocab), device="cuda") * 20.0
    # finished-beam rows: all -inf except a single frozen entry at index 0
    logprobs[3, :] = float("-inf")
    logprobs[3, 0] = -1.5
    logprobs[17, :] = float("-inf")
    logprobs[17, 0] = -0.25

    ref_v, ref_i = torch.topk(logprobs, k, dim=-1, sorted=True)
    fi_v, fi_i = _beam_topk(logprobs, k)  # vocab > 10k -> flashinfer path
    assert fi_i.dtype == torch.int64
    torch.testing.assert_close(fi_v, ref_v)
    # indices may differ only where values are -inf ties; finite entries must match
    finite = torch.isfinite(ref_v)
    assert torch.equal(fi_i[finite], ref_i[finite])


@_kernel_test
def test_beam_search_sampling_batch_diversity_rate() -> None:
    """diversity_rate wired through beam_search_sampling_batch changes beam
    selection while stored cum_log_probs stay raw."""

    batch_size = 1
    beam_width = 2
    vocab_size = 8
    max_batch_size = 2
    seq_len = 6

    seq_slots = torch.arange(batch_size, dtype=torch.int64)
    slot = seq_slots[0]

    def make_metadata() -> BeamSearchMetadata:
        return BeamSearchMetadata(
            cache_indirection=torch.zeros(
                (max_batch_size, beam_width, seq_len + 1), dtype=torch.int32),
            cum_log_probs=torch.zeros((max_batch_size, beam_width),
                                      dtype=torch.float32),
            seq_slots=seq_slots,
            seq_lens=torch.full((batch_size, ), seq_len, dtype=torch.int32),
            finished_beams=torch.zeros((max_batch_size, beam_width),
                                       dtype=torch.int32),
            pending_harvest=torch.zeros((max_batch_size, beam_width),
                                        dtype=torch.bool),
            new_log_probs=torch.zeros((max_batch_size, beam_width),
                                      dtype=torch.float32),
            predecessor_beams=torch.zeros((max_batch_size, beam_width),
                                          dtype=torch.int32),
            beam_idx_arange=torch.arange(beam_width, dtype=torch.int32),
        )

    logits = torch.full((batch_size * beam_width, vocab_size), -20.0)
    logits[0, 1] = 10.0  # beam0 top: token1 (logprob ~0)
    logits[0, 2] = 8.0  # beam0 second: token2 (logprob ~ -2)
    logits[1, 3] = 30.0  # beam1 top: token3, but cum handicap below

    def run(diversity_rate):
        metadata = _with_cba(make_metadata(),
                             max_batch_size=max_batch_size,
                             beam_width=beam_width,
                             width=seq_len + 1)
        metadata.cum_log_probs[slot] = torch.tensor([0.0, -2.5])
        tokens, _ = beam_search_sampling_batch_cba(
            logits=logits,
            beam_width_in=beam_width,
            beam_width_out=beam_width,
            beam_search_args=metadata,
            temperature=1.0,
            early_stopping=BeamSearchEarlyStop.TRUE,
            diversity_rate=diversity_rate,
            return_probs=False,
        )
        return tokens, metadata

    # Without the adjustment both winners come from beam 0, whose candidates
    # (0.0 and ~-2.0) outrank beam 1's ~-2.5.
    tokens, meta = run(0.0)
    assert meta.predecessor_beams[slot].tolist() == [0, 0]

    # rate=1.0 adds rate * source_beam_index, lifting beam 1's candidate to
    # ~-1.5 and past beam 0's second one. Assert the effect -- that beam 1 now
    # contributes -- rather than the exact winning tokens, which also depend on
    # how the candidate pool is sized.
    tokens_div, meta_div = run(1.0)
    assert 1 in meta_div.predecessor_beams[slot].tolist(), (
        "diversity_rate should let the weaker source beam win a slot")
    assert tokens_div[0].tolist() != tokens[0].tolist(), (
        "diversity_rate should change the selected tokens")

    # Stored cum_log_probs are the raw scores, not diversity-adjusted: the
    # winner descending from beam 1 keeps its raw ~-2.5 (with the +1.0
    # adjustment it would be ~-1.5).
    expected_b0 = torch.log_softmax(logits[0], dim=-1)[1]
    torch.testing.assert_close(meta_div.cum_log_probs[slot, 0], expected_b0)
    torch.testing.assert_close(meta_div.cum_log_probs[slot, 1],
                               torch.tensor(-2.5),
                               atol=1e-3,
                               rtol=1e-3)


# Poison value for buffers the op is expected to overwrite wherever it writes
# at all. Zero is a plausible real value for most of them (a token id, a
# length, a beam index), so a zero-filled buffer cannot distinguish "written
# correctly" from "never written"; these can.
_UNWRITTEN_INT = -7
_UNWRITTEN_FLOAT = -7.0


def _assert_untouched_rows_intact(meta, before, batch, max_batch):
    """Rows outside seq_slots must come back bit-identical.

    The ops index every buffer with seq_slots, so a slot-agnostic write (a
    forgotten index, a broadcast over dim 0) still produces correct output for
    the slots under test and is invisible unless the unused rows are checked.
    """
    if batch >= max_batch:
        return
    unused = slice(batch, max_batch)
    for name, orig in before.items():
        current = _cba_field(meta, name)
        assert torch.equal(current[unused], orig[unused]), (
            f"{name} rows [{batch}:{max_batch}] were modified; the op must "
            "only write the rows selected by seq_slots")


def _cba_field(meta, name):
    return getattr(meta.cba, name) if hasattr(meta.cba, name) else getattr(
        meta, name)


def _snapshot_cba_rows(meta, names):
    return {name: _cba_field(meta, name).clone() for name in names}


def _make_cba_metadata(max_batch, K, attn_len, snap_len, seq_len, prompt_len,
                       end_id, batch):
    slots = torch.arange(batch, dtype=torch.int64)
    m = BeamSearchMetadata(
        cache_indirection=torch.full((max_batch, K, attn_len),
                                     _UNWRITTEN_INT,
                                     dtype=torch.int32),
        cum_log_probs=torch.zeros((max_batch, K), dtype=torch.float32),
        new_log_probs=torch.full((max_batch, K),
                                 _UNWRITTEN_FLOAT,
                                 dtype=torch.float32),
        seq_slots=slots,
        seq_lens=torch.full((batch, ), seq_len, dtype=torch.int32),
        finished_beams=torch.zeros((max_batch, K), dtype=torch.int32),
        # One-shot latch the finish handler raises and the CBA step consumes;
        # tests set it alongside finished_beams to stage a pending harvest.
        pending_harvest=torch.zeros((max_batch, K), dtype=torch.bool),
        predecessor_beams=torch.zeros((max_batch, K), dtype=torch.int32),
        beam_idx_arange=torch.arange(K, dtype=torch.int32),
        cba=CBAState(
            end_ids=torch.full((max_batch, ), end_id, dtype=torch.int32),
            prompt_lens=torch.full((max_batch, ), prompt_len,
                                   dtype=torch.int32),
            original_tokens=torch.full((max_batch, K, attn_len),
                                       _UNWRITTEN_INT,
                                       dtype=torch.int32),
            cba_tokens=torch.full((max_batch, K, snap_len),
                                  BEAM_SEARCH_PAD_TOKEN,
                                  dtype=torch.int32),
            cba_cum_log_probs=torch.full((max_batch, K),
                                         _UNWRITTEN_FLOAT,
                                         dtype=torch.float32),
            cba_normed_scores=torch.full((max_batch, K),
                                         _CBA_NEG_INF,
                                         dtype=torch.float32),
            cba_lengths=torch.full((max_batch, K),
                                   _UNWRITTEN_INT,
                                   dtype=torch.int32),
            batch_dones=torch.zeros((max_batch, ), dtype=torch.bool),
            cba_caps=torch.full((max_batch, ), K, dtype=torch.int32),
            original_log_probs=torch.full((max_batch, K, attn_len),
                                          _UNWRITTEN_FLOAT,
                                          dtype=torch.float32),
            cba_log_probs=torch.full((max_batch, K, snap_len),
                                     _UNWRITTEN_FLOAT,
                                     dtype=torch.float32),
            max_seq_len=attn_len,
        ),
    )
    return m


@_kernel_test
def test_beam_search_cba_insert_and_slots() -> None:
    """One EOS candidate goes to CBA; slots continue with the 2 best actives."""
    K, vocab, end_id = 2, 5, 4
    prompt, gen = 2, 3
    seq_len = prompt + gen
    m = _make_cba_metadata(max_batch=2,
                           K=K,
                           attn_len=10,
                           snap_len=6,
                           seq_len=seq_len,
                           prompt_len=prompt,
                           end_id=end_id,
                           batch=1)
    # identity indirection; distinct original tokens per beam:
    # beam0 path tokens at abs pos 2..4 = [10, 11, 12]; beam1 = [20, 21, 22]
    for b in range(K):
        m.cache_indirection[0, b, :] = b
        m.cba.original_tokens[0, b, prompt:seq_len] = torch.tensor(
            [10 * (b + 1), 10 * (b + 1) + 1, 10 * (b + 1) + 2],
            dtype=torch.int32)
    m.cum_log_probs[0] = torch.tensor([-1.0, -1.2])

    logits = torch.full((K, vocab), -50.0)
    logits[0, end_id] = 10.0  # beam0 EOS: strongest candidate overall
    logits[0, 1] = 8.0  # beam0 t1: second
    logits[1, 2] = 9.0  # beam1 t2

    from tensorrt_llm._torch.pyexecutor.sampler.beam_search import \
        beam_search_sampling_batch_cba
    tokens, _ = beam_search_sampling_batch_cba(
        logits=logits,
        beam_width_in=K,
        beam_width_out=K,
        beam_search_args=m,
        temperature=1.0,
        early_stopping=0,
        length_penalty=1.0,
        return_probs=False,
    )

    # CBA got one entry: beam0 + EOS. logprob(EOS) = log_softmax([10, 8]) at
    # 10 => ~-0.127, so cum ~ -1.127, normed = cum / (gen+1)
    expected_cum = -1.0 + torch.log_softmax(logits[0], dim=-1)[end_id].item()
    assert m.cba.cba_lengths[0, 0].item() == gen + 1
    assert abs(m.cba.cba_cum_log_probs[0, 0].item() - expected_cum) < 1e-4
    assert abs(m.cba.cba_normed_scores[0, 0].item() - expected_cum / 4) < 1e-4
    assert m.cba.cba_normed_scores[0,
                                   1].item() == _CBA_NEG_INF  # only one entry
    # snapshot: beam0's generated tokens + EOS, padded
    assert m.cba.cba_tokens[0, 0].tolist() == [
        10, 11, 12, end_id, BEAM_SEARCH_PAD_TOKEN, BEAM_SEARCH_PAD_TOKEN
    ]
    # slots: (beam1,t2) ranks above (beam0,t1)? raw: b1t2 = -1.2+~0=-1.2;
    # b0t1 = -1.0-2.0=-3.0 (softmax vs 10.0) -> slot0 = (b1,t2), slot1=(b0,t1)
    assert m.predecessor_beams[0].tolist() == [1, 0]
    assert tokens[0].tolist() == [2, 1]
    # raw cums stored
    assert m.cum_log_probs[0, 0].item() > -1.5
    # not done: CBA not full
    assert not m.cba.batch_dones[0].item()
    assert (m.finished_beams[0] == FinishReason.NOT_FINISHED.value).all()

    # Verify fused Triton stage-1 (vocab >= 1024) + fused Triton CBA step match
    # the eager/compiled reference on CUDA across EOS insertion, harvest latch,
    # diversity_rate, and length_penalty.
    if torch.cuda.is_available():
        K_cu, vocab_cu, end_cu = 4, 4103, 7
        # Use distinct per-slot prompt lengths with seq_slots=[2, 0] so any
        # batch-vs-slot indexing bug on prompt_lens diverges from reference.
        slot_prompt_lens = {2: 6, 0: 3}
        slot_seq_lens = {2: 10, 0: 8}
        m_ref = _make_cba_metadata(max_batch=3,
                                   K=K_cu,
                                   attn_len=32,
                                   snap_len=16,
                                   seq_len=10,
                                   prompt_len=6,
                                   end_id=end_cu,
                                   batch=2)
        m_ref.seq_slots = torch.tensor([2, 0], dtype=torch.int64)
        m_ref.seq_lens = torch.tensor([slot_seq_lens[2], slot_seq_lens[0]],
                                      dtype=torch.int32)
        for slot, p_len in slot_prompt_lens.items():
            m_ref.cba.prompt_lens[slot] = p_len
        for s_idx, slot in enumerate((2, 0)):
            p_len = slot_prompt_lens[slot]
            s_len = slot_seq_lens[slot]
            g_len = s_len - p_len
            for b in range(K_cu):
                m_ref.cache_indirection[slot, b, :] = (b + s_idx) % K_cu
                m_ref.cba.original_tokens[slot, b, p_len:s_len] = (
                    100 * (slot + 1) + 10 * b +
                    torch.arange(g_len, dtype=torch.int32))
                m_ref.cba.original_log_probs[slot, b, p_len:s_len] = (
                    -0.1 * (b + 1) - 0.01 * torch.arange(g_len))
            m_ref.cum_log_probs[slot] = torch.tensor([-0.5, -1.0, -1.5, -2.0])
        m_ref.pending_harvest[0, 1] = True  # exercise harvest path on slot 0

        torch.manual_seed(123)
        logits_cu = torch.randn((2 * K_cu, vocab_cu),
                                dtype=torch.float32,
                                device="cpu")
        logits_cu[0, end_cu] = 12.0  # slot 2 beam 0 triggers EOS pool insertion

        def _move_meta(meta, dev):
            from dataclasses import replace
            cba_m = replace(
                meta.cba,
                end_ids=meta.cba.end_ids.to(dev),
                prompt_lens=meta.cba.prompt_lens.to(dev),
                original_tokens=meta.cba.original_tokens.to(dev),
                batch_dones=meta.cba.batch_dones.to(dev),
                cba_tokens=meta.cba.cba_tokens.to(dev),
                cba_cum_log_probs=meta.cba.cba_cum_log_probs.to(dev),
                cba_normed_scores=meta.cba.cba_normed_scores.to(dev),
                cba_lengths=meta.cba.cba_lengths.to(dev),
                cba_caps=meta.cba.cba_caps.to(dev),
                original_log_probs=meta.cba.original_log_probs.to(dev),
                cba_log_probs=meta.cba.cba_log_probs.to(dev),
            )
            return replace(
                meta,
                cache_indirection=meta.cache_indirection.to(dev),
                cum_log_probs=meta.cum_log_probs.to(dev),
                new_log_probs=meta.new_log_probs.to(dev),
                seq_slots=meta.seq_slots.to(dev),
                seq_lens=meta.seq_lens.to(dev),
                finished_beams=meta.finished_beams.to(dev),
                pending_harvest=meta.pending_harvest.to(dev),
                predecessor_beams=meta.predecessor_beams.to(dev),
                beam_idx_arange=meta.beam_idx_arange.to(dev),
                cba=cba_m,
            )

        m_ref = _move_meta(m_ref, "cpu")
        m_gpu = _move_meta(m_ref, "cuda")
        tok_ref, _ = beam_search_sampling_batch_cba(
            logits=logits_cu,
            beam_width_in=K_cu,
            beam_width_out=K_cu,
            beam_search_args=m_ref,
            temperature=1.0,
            early_stopping=0,
            length_penalty=0.8,
            diversity_rate=0.25,
            return_probs=False,
        )
        tok_gpu, _ = beam_search_sampling_batch_cba(
            logits=logits_cu.cuda(),
            beam_width_in=K_cu,
            beam_width_out=K_cu,
            beam_search_args=m_gpu,
            temperature=1.0,
            early_stopping=0,
            length_penalty=0.8,
            diversity_rate=0.25,
            return_probs=False,
        )
        torch.testing.assert_close(tok_gpu.cpu(), tok_ref, rtol=0, atol=0)
        torch.testing.assert_close(m_gpu.predecessor_beams.cpu(),
                                   m_ref.predecessor_beams,
                                   rtol=0,
                                   atol=0)
        torch.testing.assert_close(m_gpu.cache_indirection.cpu(),
                                   m_ref.cache_indirection,
                                   rtol=0,
                                   atol=0)
        torch.testing.assert_close(m_gpu.cum_log_probs.cpu(),
                                   m_ref.cum_log_probs,
                                   rtol=1e-5,
                                   atol=1e-5)
        torch.testing.assert_close(m_gpu.new_log_probs.cpu(),
                                   m_ref.new_log_probs,
                                   rtol=1e-5,
                                   atol=1e-5)
        torch.testing.assert_close(m_gpu.pending_harvest.cpu(),
                                   m_ref.pending_harvest,
                                   rtol=0,
                                   atol=0)
        torch.testing.assert_close(m_gpu.finished_beams.cpu(),
                                   m_ref.finished_beams,
                                   rtol=0,
                                   atol=0)
        torch.testing.assert_close(m_gpu.cba.cba_normed_scores.cpu(),
                                   m_ref.cba.cba_normed_scores,
                                   rtol=1e-5,
                                   atol=1e-5)
        torch.testing.assert_close(m_gpu.cba.batch_dones.cpu(),
                                   m_ref.cba.batch_dones,
                                   rtol=0,
                                   atol=0)
        torch.testing.assert_close(m_gpu.cba.original_log_probs.cpu(),
                                   m_ref.cba.original_log_probs,
                                   rtol=1e-5,
                                   atol=1e-5)
        # Empty (-inf) pool slots tie arbitrarily in torch.topk; compare every
        # populated (finite-score) CBA entry across both EOS and harvest slots.
        valid_cba = torch.isfinite(m_ref.cba.cba_normed_scores)
        assert valid_cba[0].any() and valid_cba[2].any()
        torch.testing.assert_close(m_gpu.cba.cba_lengths.cpu()[valid_cba],
                                   m_ref.cba.cba_lengths[valid_cba],
                                   rtol=0,
                                   atol=0)
        torch.testing.assert_close(m_gpu.cba.cba_tokens.cpu()[valid_cba],
                                   m_ref.cba.cba_tokens[valid_cba],
                                   rtol=0,
                                   atol=0)
        torch.testing.assert_close(m_gpu.cba.cba_cum_log_probs.cpu()[valid_cba],
                                   m_ref.cba.cba_cum_log_probs[valid_cba],
                                   rtol=1e-5,
                                   atol=1e-5)
        torch.testing.assert_close(m_gpu.cba.cba_log_probs.cpu()[valid_cba],
                                   m_ref.cba.cba_log_probs[valid_cba],
                                   rtol=1e-5,
                                   atol=1e-5)

        # Verify large common logit offset (1e9) preserves normalization precision in fused stage-1.
        from tensorrt_llm._torch.pyexecutor.sampler.ops.triton import \
            fused_beam_log_softmax_topk

        offset_logits = torch.full((1, 1024),
                                   1.0e9,
                                   dtype=torch.float32,
                                   device="cuda")
        fused_vals, _ = fused_beam_log_softmax_topk(
            offset_logits,
            beam_width_in=1,
            row_stride=1,
            top_k=2,
            slots=torch.zeros((1, ), dtype=torch.int64, device="cuda"),
            cum_log_probs=torch.zeros((1, 1),
                                      dtype=torch.float32,
                                      device="cuda"),
            pending_harvest=torch.zeros((1, 1), dtype=torch.bool,
                                        device="cuda"),
        )
        ref_val = torch.log_softmax(offset_logits.cpu(),
                                    dim=-1)[:, :2].unsqueeze(1)
        torch.testing.assert_close(fused_vals.cpu(),
                                   ref_val,
                                   rtol=1e-5,
                                   atol=1e-5)

    # Non-fp32 logits (bf16/fp16) must promote to float32 inside beam search so
    # cum_log_probs, CBA scores, and returned softmax stay float32 and match fp32.
    for lowp_dtype in (torch.bfloat16, torch.float16):
        m_low = _make_cba_metadata(max_batch=1,
                                   K=K,
                                   attn_len=10,
                                   snap_len=6,
                                   seq_len=seq_len,
                                   prompt_len=prompt,
                                   end_id=end_id,
                                   batch=1)
        for b in range(K):
            m_low.cache_indirection[0, b, :] = b
            m_low.cba.original_tokens[0, b, prompt:seq_len] = torch.tensor(
                [10 * (b + 1), 10 * (b + 1) + 1, 10 * (b + 1) + 2],
                dtype=torch.int32)
        m_low.cum_log_probs[0] = torch.tensor([-1.0, -1.2])
        low_logits = logits.to(lowp_dtype)
        low_tokens, low_softmax = beam_search_sampling_batch_cba(
            logits=low_logits,
            beam_width_in=K,
            beam_width_out=K,
            beam_search_args=m_low,
            temperature=1.0,
            early_stopping=0,
            length_penalty=1.0,
            return_probs=True,
        )
        assert low_softmax is not None and low_softmax.dtype == torch.float32
        assert m_low.cum_log_probs.dtype == torch.float32
        assert m_low.cba.cba_cum_log_probs.dtype == torch.float32
        assert low_tokens[0].tolist() == tokens[0].tolist()
        torch.testing.assert_close(m_low.cum_log_probs[0],
                                   m.cum_log_probs[0],
                                   atol=1e-4,
                                   rtol=1e-4)
        torch.testing.assert_close(m_low.cba.cba_cum_log_probs[0],
                                   m.cba.cba_cum_log_probs[0],
                                   atol=1e-4,
                                   rtol=1e-4)

    # Verify float16 logits promote to float32 before non-unit temperature division
    # (dividing [60000, 59968] by 0.5 in float16 would overflow to inf/NaN).
    fp16_overflow_logits = torch.full((K, vocab), -100.0, dtype=torch.float16)
    fp16_overflow_logits[0, end_id] = 60000.0
    fp16_overflow_logits[0, 1] = 59968.0
    fp16_overflow_logits[1, 2] = 60000.0
    m_fp16_t = _make_cba_metadata(max_batch=1,
                                  K=K,
                                  attn_len=10,
                                  snap_len=6,
                                  seq_len=seq_len,
                                  prompt_len=prompt,
                                  end_id=end_id,
                                  batch=1)
    m_fp32_t = _make_cba_metadata(max_batch=1,
                                  K=K,
                                  attn_len=10,
                                  snap_len=6,
                                  seq_len=seq_len,
                                  prompt_len=prompt,
                                  end_id=end_id,
                                  batch=1)
    for meta_t in (m_fp16_t, m_fp32_t):
        for b in range(K):
            meta_t.cache_indirection[0, b, :] = b
            meta_t.cba.original_tokens[0, b, prompt:seq_len] = torch.tensor(
                [10 * (b + 1), 10 * (b + 1) + 1, 10 * (b + 1) + 2],
                dtype=torch.int32)
        meta_t.cum_log_probs[0] = torch.tensor([-1.0, -1.2])
    tok_fp16_t, prob_fp16_t = beam_search_sampling_batch_cba(
        logits=fp16_overflow_logits,
        beam_width_in=K,
        beam_width_out=K,
        beam_search_args=m_fp16_t,
        temperature=0.5,
        early_stopping=0,
        length_penalty=1.0,
        return_probs=True,
    )
    tok_fp32_t, prob_fp32_t = beam_search_sampling_batch_cba(
        logits=fp16_overflow_logits.float(),
        beam_width_in=K,
        beam_width_out=K,
        beam_search_args=m_fp32_t,
        temperature=0.5,
        early_stopping=0,
        length_penalty=1.0,
        return_probs=True,
    )
    assert prob_fp16_t is not None and torch.isfinite(prob_fp16_t).all()
    assert torch.isfinite(m_fp16_t.cum_log_probs[0]).all()
    assert tok_fp16_t[0].tolist() == tok_fp32_t[0].tolist()
    torch.testing.assert_close(m_fp16_t.cum_log_probs[0],
                               m_fp32_t.cum_log_probs[0],
                               atol=1e-4,
                               rtol=1e-4)
    torch.testing.assert_close(prob_fp16_t, prob_fp32_t, atol=1e-4, rtol=1e-4)


@_kernel_test
@pytest.mark.parametrize("early_stopping, expect_done", [(0, True), (2, False)])
def test_beam_search_cba_done_bound_by_early_stopping(early_stopping,
                                                      expect_done) -> None:
    """The done verdict's attainability bound depends on early_stopping when
    length_penalty > 0: FALSE (0) bounds by the current length, NEVER (2) by
    max_seq_len. With the same terrible actives and full CBA, FALSE stops but
    NEVER does not (a longer sequence could still beat the worst entry)."""
    K, vocab, end_id = 2, 5, 4
    prompt, gen = 2, 3
    seq_len = prompt + gen
    m = _make_cba_metadata(max_batch=1,
                           K=K,
                           attn_len=10,
                           snap_len=6,
                           seq_len=seq_len,
                           prompt_len=prompt,
                           end_id=end_id,
                           batch=1)
    for b in range(K):
        m.cache_indirection[0, b, :] = b
        m.cba.original_tokens[0, b, prompt:seq_len] = 7
    # CBA full; worst entry (min_kept) normed = -1.5.
    m.cba.cba_normed_scores[0] = torch.tensor([-0.1, -1.5])
    m.cba.cba_cum_log_probs[0] = torch.tensor([-0.4, -6.0])
    m.cba.cba_lengths[0] = torch.tensor([4, 4], dtype=torch.int32)
    m.cba.cba_tokens[0, :, :4] = 9
    # best active candidate cum ~ -9.4 (=-8 + log(1/4)). cand_len = gen+1 = 4,
    # max_gen = max_seq_len - prompt = 8. attainable:
    #   FALSE: -9.4/4 = -2.35 <= -1.5 -> done
    #   NEVER: -9.4/8 = -1.17;  -1.5 < -1.17 -> not done
    m.cum_log_probs[0] = torch.tensor([-8.0, -9.0])
    logits = torch.full((K, vocab), 0.0)  # uniform, no EOS domination
    logits[:, end_id] = -50.0

    from tensorrt_llm._torch.pyexecutor.sampler.beam_search import \
        beam_search_sampling_batch_cba
    beam_search_sampling_batch_cba(
        logits=logits,
        beam_width_in=K,
        beam_width_out=K,
        beam_search_args=m,
        temperature=1.0,
        early_stopping=early_stopping,
        length_penalty=1.0,
        return_probs=False,
    )
    assert m.cba.batch_dones[0].item() is expect_done
    # A beam with no reason of its own ends because the pool can no longer be
    # beaten, not because it hit a token, so the verdict publishes LENGTH.
    expected_reason = (FinishReason.LENGTH.value
                       if expect_done else FinishReason.NOT_FINISHED.value)
    assert (m.finished_beams[0] == expected_reason).all()
    # CBA untouched either way (no eligible end candidates this step).
    assert torch.allclose(m.cba.cba_normed_scores[0], torch.tensor([-0.1,
                                                                    -1.5]))


@_kernel_test
@pytest.mark.parametrize("penalty_as_tensor", [False, True])
def test_beam_search_cba_length_penalty_orders_pool(penalty_as_tensor) -> None:
    """A longer EOS candidate overtakes a shorter pool entry only with a penalty."""
    K, vocab, end_id = 2, 5, 4
    prompt, gen = 2, 3

    def run(length_penalty):
        m = _make_cba_metadata(max_batch=2,
                               K=K,
                               attn_len=10,
                               snap_len=6,
                               seq_len=prompt + gen,
                               prompt_len=prompt,
                               end_id=end_id,
                               batch=1)
        for beam in range(K):
            m.cache_indirection[0, beam, :] = beam
        m.cba.original_tokens[0, 0,
                              prompt:prompt + gen] = torch.tensor([10, 11, 12])
        # The already-finished short path wins on raw score (-1 > -2).
        m.cba.cba_cum_log_probs[0, 0] = -1.0
        m.cba.cba_normed_scores[0, 0] = -1.0
        m.cba.cba_lengths[0, 0] = 1
        m.cba.cba_tokens[0, 0, 0] = 77
        m.cum_log_probs[0] = torch.tensor([-2.0, -10.0])
        logits = torch.full((K, vocab), -50.0)
        logits[0, end_id] = 10.0
        logits[0, 1] = 0.0
        logits[1, 2] = 10.0
        expected_eos_score = -2.0 + torch.log_softmax(logits[0], dim=-1)[end_id]
        penalty = torch.tensor([length_penalty
                                ]) if penalty_as_tensor else length_penalty
        before = _snapshot_cba_rows(
            m, ("cache_indirection", "cum_log_probs", "new_log_probs",
                "finished_beams", "predecessor_beams", "original_tokens",
                "cba_tokens", "cba_cum_log_probs", "cba_normed_scores",
                "cba_lengths", "batch_dones"))
        beam_search_sampling_batch_cba(logits=logits,
                                       beam_width_in=K,
                                       beam_width_out=K,
                                       beam_search_args=m,
                                       temperature=1.0,
                                       early_stopping=0,
                                       length_penalty=penalty,
                                       return_probs=False)
        _assert_untouched_rows_intact(m, before, batch=1, max_batch=2)
        seeded_path = m.cba.cba_tokens[0, :, 0] == 77
        eos_path = m.cba.cba_lengths[0] == gen + 1
        assert seeded_path.sum().item() == eos_path.sum().item() == 1
        torch.testing.assert_close(m.cba.cba_cum_log_probs[0, seeded_path],
                                   torch.tensor([-1.0]))
        torch.testing.assert_close(m.cba.cba_cum_log_probs[0, eos_path],
                                   expected_eos_score.unsqueeze(0))
        return m.cba

    off, on = run(0.0), run(1.0)
    torch.testing.assert_close(off.cba_cum_log_probs[0].sort().values,
                               on.cba_cum_log_probs[0].sort().values)
    torch.testing.assert_close(off.cba_normed_scores[0],
                               off.cba_cum_log_probs[0])
    torch.testing.assert_close(on.cba_normed_scores[0],
                               on.cba_cum_log_probs[0] / on.cba_lengths[0])
    best_off = off.cba_normed_scores[0].argmax().item()
    best_on = on.cba_normed_scores[0].argmax().item()
    assert off.cba_lengths[0, best_off].item() == 1
    assert off.cba_tokens[0, best_off, 0].item() == 77
    assert on.cba_lengths[0, best_on].item() == 4
    assert on.cba_tokens[0, best_on, :4].tolist() == [10, 11, 12, end_id]


@_kernel_test
def test_beam_search_cba_replace_min() -> None:
    """A better finished path replaces the worst CBA entry when full."""
    K, vocab, end_id = 2, 5, 4
    prompt, gen = 2, 3
    seq_len = prompt + gen
    m = _make_cba_metadata(max_batch=1,
                           K=K,
                           attn_len=10,
                           snap_len=6,
                           seq_len=seq_len,
                           prompt_len=prompt,
                           end_id=end_id,
                           batch=1)
    for b in range(K):
        m.cache_indirection[0, b, :] = b
        m.cba.original_tokens[0, b, prompt:seq_len] = 30 + b
    m.cba.cba_normed_scores[0] = torch.tensor([-0.5, -2.0])
    m.cba.cba_cum_log_probs[0] = torch.tensor([-2.0, -8.0])
    m.cba.cba_lengths[0] = torch.tensor([4, 4], dtype=torch.int32)
    m.cba.cba_tokens[0, :, :4] = 5
    # beam0 emits EOS with cum ~ -4.0 -> normed -1.0: beats -2.0, not -0.5
    m.cum_log_probs[0] = torch.tensor([-4.0, -4.2])
    logits = torch.full((K, vocab), -50.0)
    logits[0, end_id] = 10.0
    logits[0, 1] = 9.0
    logits[1, 2] = 9.5

    from tensorrt_llm._torch.pyexecutor.sampler.beam_search import \
        beam_search_sampling_batch_cba
    beam_search_sampling_batch_cba(
        logits=logits,
        beam_width_in=K,
        beam_width_out=K,
        beam_search_args=m,
        temperature=1.0,
        early_stopping=0,
        length_penalty=1.0,
        return_probs=False,
    )
    expected_cum = -4.0 + torch.log_softmax(logits[0], dim=-1)[end_id].item()
    assert abs(m.cba.cba_normed_scores[0, 0].item() - (-0.5)) < 1e-6
    assert abs(m.cba.cba_normed_scores[0, 1].item() - expected_cum / 4) < 1e-4
    assert m.cba.cba_tokens[0, 1].tolist()[:4] == [30, 30, 30, end_id]


@_kernel_test
def test_beam_search_cba_harvest_latch_clears_after_refill() -> None:
    """A harvested slot must not be harvested again on the next step.

    The harvest mask reads first_finish_reasons, which is also the request's
    persistent output finish reason and so survives the refill. Reading it as
    a transient latch means the *new* continuation occupying that slot looks
    finished on the following step: it gets harvested a second time, the pool
    gains an entry for a hypothesis that never ended, and the request can be
    declared done early.
    """
    from tensorrt_llm._torch.pyexecutor.sampler.beam_search import \
        beam_search_sampling_batch_cba

    K, vocab, end_id = 2, 6, 5
    prompt, gen = 2, 3
    seq_len = prompt + gen
    m = _make_cba_metadata(max_batch=1,
                           K=K,
                           attn_len=10,
                           snap_len=6,
                           seq_len=seq_len,
                           prompt_len=prompt,
                           end_id=end_id,
                           batch=1)
    for b in range(K):
        m.cache_indirection[0, b, :] = b
        m.cba.original_tokens[0, b, prompt:seq_len] = torch.tensor(
            [70 + b, 71 + b, 72 + b], dtype=torch.int32)
    m.cum_log_probs[0] = torch.tensor([-1.5, -2.0])
    # Step 1: beam 0 was latched STOP_WORDS by the finish handler.
    m.finished_beams[0, 0] = FinishReason.STOP_WORDS.value
    m.pending_harvest[0, 0] = True

    logits = torch.full((K, vocab), -50.0)
    logits[0, 1] = 10.0  # ignored: beam 0 is harvested, not expanded
    logits[1, 2] = 9.0
    logits[1, 3] = 8.0

    tokens, _ = beam_search_sampling_batch_cba(
        logits=logits,
        beam_width_in=K,
        beam_width_out=K,
        beam_search_args=m,
        temperature=1.0,
        early_stopping=0,
        length_penalty=1.0,
        return_probs=False,
    )
    # harvested: beam0's own path (incl. the stop word already recorded),
    # length = gen (no appended token), normed = cum / gen
    assert m.cba.cba_lengths[0, 0].item() == gen
    assert abs(m.cba.cba_cum_log_probs[0, 0].item() - (-1.5)) < 1e-6
    assert abs(m.cba.cba_normed_scores[0, 0].item() - (-1.5 / gen)) < 1e-6
    assert m.cba.cba_tokens[0, 0].tolist() == [
        70, 71, 72, BEAM_SEARCH_PAD_TOKEN, BEAM_SEARCH_PAD_TOKEN,
        BEAM_SEARCH_PAD_TOKEN
    ]
    # both slots refilled from beam1 (beam0's row was masked)
    assert m.predecessor_beams[0].tolist() == [1, 1]
    assert tokens[0].tolist() == [2, 3]

    # The next step must leave this single harvested entry unchanged.
    entries_after_first = int((m.cba.cba_normed_scores[0]
                               > _CBA_NEG_INF).sum().item())
    assert entries_after_first == 1, "the stop-word beam should be pooled once"
    harvested_entry = {
        name: getattr(m.cba, name)[0, 0].clone()
        for name in ("cba_tokens", "cba_lengths", "cba_cum_log_probs",
                     "cba_normed_scores")
    }

    # Step 3: run again. Neither slot finished this step -- they hold the
    # continuations that refilled them, and the finish handler latched nothing
    # new, so nothing may be harvested.
    m.seq_lens = torch.full((1, ), seq_len + 1, dtype=torch.int32)
    logits2 = torch.full((K, vocab), -50.0)
    logits2[0, 1] = 7.0
    logits2[1, 2] = 6.0

    beam_search_sampling_batch_cba(
        logits=logits2,
        beam_width_in=K,
        beam_width_out=K,
        beam_search_args=m,
        temperature=1.0,
        early_stopping=0,
        length_penalty=1.0,
        return_probs=False,
    )
    for name, expected in harvested_entry.items():
        torch.testing.assert_close(getattr(m.cba, name)[0, 0],
                                   expected,
                                   rtol=0,
                                   atol=0)
    # Step 4: the refilled continuation must not be pooled or masked again.
    entries_after_second = int((m.cba.cba_normed_scores[0]
                                > _CBA_NEG_INF).sum().item())
    assert entries_after_second == entries_after_first, (
        f"pool grew from {entries_after_first} to {entries_after_second}: an "
        "unfinished continuation was harvested because the stop-word latch "
        "outlived the refill")
    assert not m.cba.batch_dones[0].item(), (
        "request finished early: the re-harvest emptied the beam slots")


@_kernel_test
def test_beam_search_cba_reorders_stop_window() -> None:
    """The finish handler's stop-word window must follow beam swaps."""
    from tensorrt_llm._torch.pyexecutor.sampler.beam_search import \
        beam_search_sampling_batch_cba

    K, vocab, end_id = 2, 6, 5
    prompt, gen = 2, 3
    seq_len = prompt + gen
    m = _make_cba_metadata(max_batch=1,
                           K=K,
                           attn_len=10,
                           snap_len=6,
                           seq_len=seq_len,
                           prompt_len=prompt,
                           end_id=end_id,
                           batch=1)
    for b in range(K):
        m.cache_indirection[0, b, :] = b
    m.cum_log_probs[0] = torch.tensor([-5.0, -1.0])
    # window rows distinguishable per beam
    allocation = torch.zeros(2 * 3 * K, dtype=torch.int32)
    stop_window = allocation[:3 * K].view(3, 1, K)
    stop_window[:, 0, 0] = 100
    stop_window[:, 0, 1] = 200
    m.stop_words_metadata = torch.tensor([[allocation.data_ptr(), 0, 0, 3, K]],
                                         dtype=torch.int64)

    # beam1 dominates: both slots descend from beam 1
    logits = torch.full((K, vocab), -50.0)
    logits[1, 2] = 10.0
    logits[1, 3] = 9.0

    beam_search_sampling_batch_cba(
        logits=logits,
        beam_width_in=K,
        beam_width_out=K,
        beam_search_args=m,
        temperature=1.0,
        early_stopping=0,
        return_probs=False,
    )
    assert m.predecessor_beams[0].tolist() == [1, 1]
    # both window rows must now hold beam 1's history
    assert stop_window[:, 0, 0].tolist() == [200, 200, 200]
    assert stop_window[:, 0, 1].tolist() == [200, 200, 200]


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("speculative_d2h", [False, True])
@pytest.mark.parametrize("early_eos", [False, True], ids=["length", "eos"])
def test_beam_search_handoff_keeps_receiving_rank_in_step(
        speculative_d2h: bool, early_eos: bool) -> None:
    """A pipeline-parallel rank that does not sample keeps beam search in step.

    Only the last pipeline-parallel rank samples; every other rank updates its
    requests from the host state that rank hands it. Drive one sampler as the
    sampling rank and another that only receives that host state, through the
    context step, the generation steps and the finishing step, and check that
    after every step the receiver holds the sampler's beams and the cache
    indirection its next forward reads, and finishes with the same final beams.
    """
    beam_width = 3
    max_tokens = 6
    vocab_size = 32
    end_id = vocab_size - 1 if early_eos else -1
    num_steps = 2 if early_eos else max_tokens
    prompts = [[1, 2, 3], [4, 5, 6, 7]]
    sampling_params = SamplingParams(n=beam_width,
                                     best_of=beam_width,
                                     use_beam_search=True)

    def make_sampler() -> TorchSampler:
        return TorchSampler(
            TorchSampler.Args(
                max_seq_len=32,
                max_draft_len=0,
                max_num_sequences=len(prompts),
                max_beam_width=beam_width,
                max_total_draft_tokens=0,
                disable_overlap_scheduler=True,
                share_beam_search_state=True,
                enable_speculative_beam_history_d2h=speculative_d2h,
            ))

    def make_requests() -> list[LlmRequest]:
        return [
            LlmRequest(
                request_id=slot,
                seq_slot=slot,
                input_tokens=prompt,
                max_new_tokens=max_tokens,
                end_id=end_id,
                sampling_config=SamplingConfig(
                    sampling_params._get_sampling_config()),
                return_log_probs=True,
                num_logprobs=0,
                is_streaming=False,
            ) for slot, prompt in enumerate(prompts)
        ]

    generator = torch.Generator(device="cuda").manual_seed(0)
    logits = [
        torch.randn(
            (len(prompts) * (1 if step == 0 else beam_width), vocab_size),
            device="cuda",
            generator=generator,
        ) for step in range(num_steps)
    ]
    eos_scores: tuple[list[float], float] | None = None
    if early_eos:
        # Start distinct live beams, then fill the completed pool before the
        # length limit, with no finished beam in the predictor's previous step.
        logits[0].fill_(-100.0)
        logits[0][:, :beam_width] = torch.arange(beam_width,
                                                 0,
                                                 -1,
                                                 device="cuda")
        logits[1].fill_(-100.0)
        logits[1][:, end_id] = 100.0
        eos_scores = (
            logits[0][0].log_softmax(-1)[:beam_width].tolist(),
            logits[1][0].log_softmax(-1)[end_id].item(),
        )
    sampling_rank, receiving_rank = make_sampler(), make_sampler()
    sampled_requests, received_requests = make_requests(), make_requests()
    sampled_store = sampling_rank.store.beam_search_store
    received_store = receiving_rank.store.beam_search_store
    assert sampled_store is not None and received_store is not None
    received_store.cache_indirection.fill_(-1)

    for step, step_logits in enumerate(logits):
        scheduled = ScheduledRequests()
        if step == 0:
            scheduled.context_requests_last_chunk = sampled_requests
        else:
            scheduled.generation_requests = sampled_requests
        state = sampling_rank.sample_async(
            scheduled,
            model_outputs={"logits": step_logits},
            num_context_logits_prefix_sum=(list(range(len(prompts) + 1))
                                           if step == 0 else [0]),
        )
        assert state.sampler_event is not None
        state.sampler_event.synchronize()
        with patch.object(sampling_rank._beam_search,
                          "prepare_cba_group_host",
                          wraps=sampling_rank._beam_search.
                          prepare_cba_group_host) as snapshot:
            sampling_rank.prepare_pp_relay(state)
        if speculative_d2h and early_eos and step == num_steps - 1:
            assert snapshot.call_count == 1
            assert snapshot.call_args.args[0] == sampled_requests
        assert state.host is not None and state.host.beam_relay is not None
        relay = state.host.beam_relay
        assert relay.predecessor_beams.shape == (len(prompts), beam_width)
        # The receiving rank gets only the host state, serialized between processes.
        relayed = SampleStateTorch(requests=received_requests,
                                   host=pickle.loads(pickle.dumps(state.host)))
        sampling_rank.update_requests(state)
        receiving_rank.update_requests(relayed)

        for sampled, received in zip(sampled_requests, received_requests):
            assert [
                received.get_tokens(beam) for beam in range(beam_width)
            ] == [sampled.get_tokens(beam) for beam in range(beam_width)]
            assert received.is_finished == sampled.is_finished
            assert sampled.is_finished == (step == num_steps - 1)
            # The next forward attends over every position the request holds.
            num_positions = sampled.max_beam_num_tokens
            slot = sampled.py_seq_slot
            assert torch.equal(
                received_store.cache_indirection[slot, :, :num_positions],
                sampled_store.cache_indirection[slot, :, :num_positions])
            for request in (sampled, received):
                if not request.is_finished:
                    request.state = LlmRequestState.GENERATION_IN_PROGRESS
                    request.decoding_iter = request.py_decoding_iter

    for sampled, received in zip(sampled_requests, received_requests):
        assert sampled.is_finished
        assert received.py_result.log_probs == sampled.py_result.log_probs
        assert received.py_result.cum_log_probs == sampled.py_result.cum_log_probs
        if early_eos:
            assert eos_scores is not None
            context_log_probs, eos_log_prob = eos_scores
            prompt = prompts[sampled.py_seq_slot]
            for beam in range(beam_width):
                assert sampled.get_tokens(beam) == prompt + [beam, end_id]
                log_probs = sampled.py_result.log_probs[beam]
                assert len(log_probs) == num_steps
                expected = [context_log_probs[beam], eos_log_prob]
                assert [
                    log_probs[0][beam].logprob, log_probs[1][end_id].logprob
                ] == pytest.approx(expected)
                assert sampled.py_result.cum_log_probs[beam] == pytest.approx(
                    sum(expected))


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("beam_width_array", [None, [2, 3, 4]],
                         ids=["fixed", "widening"])
def test_beam_search_handoff_returns_context_only_first_tokens(
    beam_width_array: list[int] | None, ) -> None:
    """A pipeline-parallel rank that does not sample returns the sampled first tokens.

    A context-only (disaggregated prefill) request ends with its context step
    and returns each beam's first token with its cumulative log-prob, which
    the generation server starts its beams from. The first pipeline-parallel
    rank returns them, but only the last one samples: drive one sampler as the
    sampling rank and another that only receives its host state, and check
    that both return the first tokens and log-probs selected by the logits.
    """
    beam_width = max(beam_width_array) if beam_width_array else 3
    active_width = beam_width_array[0] if beam_width_array else beam_width
    vocab_size = 32
    prompts = [[1, 2, 3], [4, 5, 6, 7]]
    request_ids = [71, 29]
    seq_slots = [2, 0]
    sampling_params = SamplingParams(n=beam_width,
                                     best_of=beam_width,
                                     use_beam_search=True,
                                     beam_width_array=beam_width_array)

    def make_sampler() -> TorchSampler:
        return TorchSampler(
            TorchSampler.Args(
                max_seq_len=32,
                max_draft_len=0,
                max_num_sequences=max(seq_slots) + 1,
                max_beam_width=beam_width,
                max_total_draft_tokens=0,
                disable_overlap_scheduler=True,
                share_beam_search_state=True,
            ))

    def make_requests(
        request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        max_new_tokens=1,
    ) -> list[LlmRequest]:
        return [
            LlmRequest(
                request_id=request_id,
                seq_slot=slot,
                input_tokens=prompt,
                max_new_tokens=max_new_tokens,
                end_id=-1,
                sampling_config=SamplingConfig(
                    sampling_params._get_sampling_config()),
                is_streaming=False,
                llm_request_type=request_type,
            )
            for request_id, slot, prompt in zip(request_ids, seq_slots, prompts)
        ]

    sampling_rank, receiving_rank = make_sampler(), make_sampler()
    received_store = receiving_rank.store.beam_search_store
    assert received_store is not None
    # Nothing on a rank that does not sample writes them; make that visible.
    received_store.cum_log_probs.fill_(float("nan"))
    sampled_requests, received_requests = make_requests(), make_requests()

    scheduled = ScheduledRequests()
    scheduled.context_requests_last_chunk = sampled_requests
    expected_tokens = [[8, 3, 17, 14][:beam_width], [12, 5, 21,
                                                     18][:beam_width]]
    logits = torch.full((len(prompts), vocab_size), -10.0)
    logits[0, expected_tokens[0]] = torch.tensor([4.0, 2.0, 1.0,
                                                  -2.0][:beam_width])
    logits[1, expected_tokens[1]] = torch.tensor([1.0, 0.0, -2.0,
                                                  -3.0][:beam_width])
    expected_log_probs = logits.log_softmax(-1)
    state = sampling_rank.sample_async(
        scheduled,
        model_outputs={"logits": logits.cuda()},
        num_context_logits_prefix_sum=list(range(len(prompts) + 1)),
    )
    assert state.sampler_event is not None
    state.sampler_event.synchronize()
    sampling_rank.prepare_pp_relay(state)
    # The receiving rank gets only the host state, serialized between processes.
    relayed = SampleStateTorch(requests=received_requests,
                               host=pickle.loads(pickle.dumps(state.host)))
    sampling_rank.update_requests(state)
    with patch.object(
            torch.Tensor,
            "cpu",
            side_effect=AssertionError("relayed scores must stay on the host")):
        receiving_rank.update_requests(relayed)

    for row, (sampled,
              received) in enumerate(zip(sampled_requests, received_requests)):
        for request in (sampled, received):
            first_gen_log_probs = request.py_result.first_gen_log_probs
            assert first_gen_log_probs is not None
            assert len(first_gen_log_probs) == beam_width
            for beam, token in enumerate(expected_tokens[row][:active_width]):
                assert request.get_tokens(beam) == prompts[row] + [token]
                assert list(first_gen_log_probs[beam]) == [token]
                assert first_gen_log_probs[beam][
                    token].logprob == pytest.approx(
                        expected_log_probs[row, token].item())
            for beam in range(active_width, beam_width):
                assert request.get_tokens(beam) == prompts[row]
                assert list(first_gen_log_probs[beam]) == [prompts[row][-1]]
                assert first_gen_log_probs[beam][prompts[row]
                                                 [-1]].logprob == float("-inf")
            assert request.is_finished_due_to_length

    harness = CoordinatorHarness()
    harness.send(*received_requests)
    native_handoffs = []
    for request in received_requests:
        assert harness.in_transfer(request)
        response = request.create_response()
        assert response is not None
        handoff = response.result.get_result().context_phase_params
        assert handoff is not None
        assert list(handoff.first_gen_tokens) == [
            request.get_tokens(beam)[-1] for beam in range(beam_width)
        ]
        native_handoffs.append(handoff)

    generation_sampler, reference_sampler = make_sampler(), make_sampler()
    generation_requests = [
        LlmRequest(
            request_id=request_id,
            seq_slot=slot,
            input_tokens=prompt,
            max_new_tokens=4,
            end_id=-1,
            sampling_config=SamplingConfig(
                sampling_params._get_sampling_config()),
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
            context_phase_params=handoff,
        ) for request_id, slot, prompt, handoff in zip(request_ids, seq_slots,
                                                       prompts, native_handoffs)
    ]
    admission = ScheduledRequests()
    admission.context_requests_last_chunk = generation_requests
    generation_sampler.setup_sampler_step(admission)
    executor = PyExecutor.__new__(PyExecutor)
    executor.sampler = generation_sampler
    for request, context in zip(generation_requests, received_requests):
        request.py_decoding_iter = request.decoding_iter = 1
        request.py_disaggregated_params = DisaggregatedParams(
            request_type="generation_only",
            first_gen_log_probs=context.py_result.first_gen_log_probs,
        )
        assert executor._update_sampler_state_for_disagg_gen_request(
            request, beam_width, request.context_phase_params.first_gen_tokens)
        py_executor._import_first_gen_tokens(request, beam_width)
        for beam in range(active_width, beam_width):
            assert request.get_tokens(beam) == prompts[request_ids.index(
                request.py_request_id)]

    reference_requests = make_requests(
        LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION, 4)
    reference_batch = ScheduledRequests()
    reference_batch.context_requests_last_chunk = reference_requests
    reference_state = reference_sampler.sample_async(
        reference_batch,
        model_outputs={"logits": logits.cuda()},
        num_context_logits_prefix_sum=list(range(len(prompts) + 1)),
    )
    reference_sampler.update_requests(reference_state)
    generator = torch.Generator(device="cuda").manual_seed(47)
    for step in range(1, 4):
        step_logits = torch.randn(
            (len(prompts) * beam_width, vocab_size),
            device="cuda",
            generator=generator,
        )
        width = beam_width_array[min(step,
                                     len(beam_width_array) -
                                     1)] if beam_width_array else beam_width
        for sampler, requests in (
            (reference_sampler, reference_requests),
            (generation_sampler, generation_requests),
        ):
            for request in requests:
                request.state = LlmRequestState.GENERATION_IN_PROGRESS
                request.decoding_iter = request.py_decoding_iter
            batch = ScheduledRequests()
            batch.generation_requests = requests
            sampled = sampler.sample_async(
                batch,
                model_outputs={"logits": step_logits},
                num_context_logits_prefix_sum=[0],
            )
            assert sampled.sampler_event is not None
            sampled.sampler_event.synchronize()
            assert sampled.host.beam_relay.beam_widths == [width] * len(prompts)
            sampler.prepare_pp_relay(sampled)
            sampler.update_requests(sampled)
        for generated, reference in zip(generation_requests,
                                        reference_requests):
            assert [
                generated.get_tokens(beam) for beam in range(beam_width)
            ] == [reference.get_tokens(beam) for beam in range(beam_width)]
            assert torch.equal(
                generation_sampler.store.beam_search_store.cum_log_probs[
                    generated.py_seq_slot, :width],
                reference_sampler.store.beam_search_store.cum_log_probs[
                    reference.py_seq_slot, :width],
            )
    assert all(request.is_finished for request in generation_requests)


@pytest.fixture
def beam_relay_finishing_step(
) -> tuple[TorchSampler, TorchSampler, SampleStateTorch, list[LlmRequest]]:
    beam_width = 2
    prompts = [[1, 2, 3], [4, 5, 6]]
    sampling_params = SamplingParams(n=beam_width,
                                     best_of=beam_width,
                                     use_beam_search=True)

    def make_sampler() -> TorchSampler:
        return TorchSampler(
            TorchSampler.Args(max_seq_len=16,
                              max_draft_len=0,
                              max_num_sequences=len(prompts),
                              max_beam_width=beam_width,
                              max_total_draft_tokens=0,
                              disable_overlap_scheduler=True,
                              share_beam_search_state=True))

    def make_requests() -> list[LlmRequest]:
        return [
            LlmRequest(request_id=slot,
                       seq_slot=slot,
                       input_tokens=prompt,
                       max_new_tokens=1,
                       end_id=-1,
                       sampling_config=SamplingConfig(
                           sampling_params._get_sampling_config()),
                       is_streaming=False)
            for slot, prompt in enumerate(prompts)
        ]

    sampling_rank, receiving_rank = make_sampler(), make_sampler()
    requests = make_requests()
    scheduled = ScheduledRequests()
    scheduled.context_requests_last_chunk = requests
    state = sampling_rank.sample_async(
        scheduled,
        model_outputs={
            "logits":
            torch.arange(32, dtype=torch.float32, device="cuda").reshape(2, 16)
        },
        num_context_logits_prefix_sum=[0, 1, 2],
    )
    assert state.sampler_event is not None
    state.sampler_event.synchronize()
    return sampling_rank, receiving_rank, state, make_requests()


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("batched", [False, True], ids=["single", "batched"])
def test_beam_search_handoff_tolerates_cancellation_during_history_copy(
    beam_relay_finishing_step: tuple[TorchSampler, TorchSampler,
                                     SampleStateTorch, list[LlmRequest]],
    batched: bool,
) -> None:
    sampling_rank, receiving_rank, state, received_requests = beam_relay_finishing_step
    cancelled_request = state.requests[0]
    tokens_before = [
        cancelled_request.get_tokens(beam)
        for beam in range(cancelled_request.py_beam_width)
    ]
    assert state.beam_history_builders is not None
    state.beam_history_builders[
        0] = sampling_rank._beam_search._speculative_builder(cancelled_request)
    state.beam_histories_deferred = batched
    copy_wait_started, cancellation_done = Event(), Event()

    # The history copy's wait (synchronize_stream, which may wait on a
    # blocking event rather than the stream) holds until the cancellation.
    def wait_for_cancellation(stream: torch.cuda.Stream, kind: str,
                              **kwargs: Any) -> None:
        copy_wait_started.set()
        assert cancellation_done.wait(timeout=10)
        synchronize_stream(stream, kind, **kwargs)

    def cancel_request() -> None:
        try:
            assert copy_wait_started.wait(timeout=10)
            cancelled_request.finish_by_reason(FinishReason.CANCELLED)
        finally:
            cancellation_done.set()

    with ThreadPoolExecutor(max_workers=1) as executor:
        cancellation = executor.submit(cancel_request)
        with patch(
                "tensorrt_llm._torch.pyexecutor.sampler.beam_search."
                "synchronize_stream", wait_for_cancellation):
            sampling_rank.prepare_pp_relay(state)
        cancellation.result(timeout=10)

    relayed = SampleStateTorch(requests=received_requests,
                               host=pickle.loads(pickle.dumps(state.host)))
    # PP ranks process the preceding batch's cancellation before this batch's update.
    received_requests[0].finish_by_reason(FinishReason.CANCELLED)
    for sampler, sample_state in ((sampling_rank, state), (receiving_rank,
                                                           relayed)):
        sampler.update_requests(sample_state)
        cancelled, healthy = sample_state.requests
        assert cancelled.state == LlmRequestState.GENERATION_COMPLETE
        assert [
            cancelled.get_tokens(beam)
            for beam in range(cancelled.py_beam_width)
        ] == tokens_before
        assert healthy.is_finished
        assert [
            healthy.get_tokens(beam) for beam in range(healthy.py_beam_width)
        ] == [[4, 5, 6, 15], [4, 5, 6, 14]]


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("batched", [False, True], ids=["single", "batched"])
@pytest.mark.parametrize(
    "missing_history, error_message",
    [(False, "beam snapshot allocation failed"),
     (True, "Final beam builder returned no history")],
    ids=["exception", "missing_history"],
)
def test_prepare_pp_relay_raises_builder_errors(
    beam_relay_finishing_step: tuple[TorchSampler, TorchSampler,
                                     SampleStateTorch, list[LlmRequest]],
    missing_history: bool,
    error_message: str,
    batched: bool,
) -> None:
    sampling_rank, _, state, _ = beam_relay_finishing_step
    assert state.beam_history_builders is not None

    def fail_snapshot() -> BeamHistory | None:
        if missing_history:
            return None
        raise torch.OutOfMemoryError("beam snapshot allocation failed")

    state.beam_history_builders[0] = fail_snapshot
    state.beam_histories_deferred = batched

    def fail_batch(_requests: list[LlmRequest]) -> list[BeamHistory | None]:
        return [fail_snapshot(), None]

    with patch.object(sampling_rank._beam_search,
                      "build_deferred_beam_histories", fail_batch):
        with pytest.raises(RuntimeError, match=error_message):
            sampling_rank.prepare_pp_relay(state)


@pytest.mark.threadleak(enabled=False)
def test_beam_search_handoff_requires_final_history(
    beam_relay_finishing_step: tuple[TorchSampler, TorchSampler,
                                     SampleStateTorch, list[LlmRequest]],
) -> None:
    sampling_rank, receiving_rank, state, received_requests = beam_relay_finishing_step
    sampling_rank.prepare_pp_relay(state)
    relayed = SampleStateTorch(requests=received_requests,
                               host=pickle.loads(pickle.dumps(state.host)))
    assert relayed.host is not None and relayed.host.beam_relay is not None
    histories = relayed.host.beam_relay.beam_histories
    assert histories is not None
    del histories[received_requests[0].py_request_id]
    with pytest.raises(RuntimeError,
                       match="Missing relayed final beam history"):
        receiving_rank.update_requests(relayed)


@pytest.mark.threadleak(enabled=False)
def test_beam_search_handoff_requires_request_order(
    beam_relay_finishing_step: tuple[TorchSampler, TorchSampler,
                                     SampleStateTorch, list[LlmRequest]],
) -> None:
    sampling_rank, receiving_rank, state, received_requests = beam_relay_finishing_step
    sampling_rank.prepare_pp_relay(state)
    relayed = SampleStateTorch(requests=list(reversed(received_requests)),
                               host=pickle.loads(pickle.dumps(state.host)))
    with pytest.raises(AssertionError, match="relay request order"):
        receiving_rank.update_requests(relayed)


def create_default_sampler(test_params: GeneralTestParams) -> TorchSampler:
    sampler = TorchSampler(
        TorchSampler.Args(
            max_seq_len=test_params.max_seq_len,
            max_draft_len=0,
            max_num_sequences=test_params.max_batch_size,
            max_beam_width=test_params.max_beam_width,
            max_total_draft_tokens=0,
            disable_overlap_scheduler=True,
        ))
    max_beam_width = sampler.max_beam_width
    max_seq_len = sampler.max_seq_len
    max_batch_size = sampler.max_num_sequences

    # perform assertion tests for the selected parameter
    assert max_beam_width > test_params.beam_width, "Max beam width must be greater than beam width"
    assert max_seq_len > test_params.seq_len, "Max sequence length must be greater than sequence length"
    assert max_batch_size > test_params.batch_size, "Max batch size must be greater than batch size"
    assert max_batch_size > test_params.seq_slot, "Max batch size must be greater than sequence slot"
    beam_search_store = sampler.store.beam_search_store
    assert beam_search_store is not None
    assert beam_search_store.cache_indirection is not None
    assert beam_search_store.cache_indirection.shape == (
        max_batch_size, max_beam_width,
        max_seq_len), "Cache indirection shape mismatch"
    assert beam_search_store.original_tokens is not None
    assert beam_search_store.original_tokens.shape == (
        max_batch_size, max_beam_width,
        max_seq_len), "Original tokens shape mismatch"
    return sampler


def test_beam_groups_split_context_and_generation_rows() -> None:
    """A context and a generation request with the same beam widths are sampled
    in separate steps.

    Under different beam width arrays the two can share (beam_width_in,
    beam_width_out), while the forward lays out one logits row for the context
    request and max_beam_width rows for the generation one.
    """
    max_beam_width = 2
    sampler = TorchSampler(
        TorchSampler.Args(max_seq_len=16,
                          max_draft_len=0,
                          max_num_sequences=2,
                          max_beam_width=max_beam_width,
                          max_total_draft_tokens=0))
    context = make_beam_request([2, 2], max_beam_width=max_beam_width)
    generation = make_beam_request([1, 2], max_beam_width=max_beam_width)
    generation.py_seq_slot = 1
    generation.state = LlmRequestState.GENERATION_IN_PROGRESS
    set_beam_iteration(generation, 1)
    batch = [context, generation]
    context_params, generation_params = (BeamSearchParams.from_request(r)
                                         for r in batch)
    assert context_params[:2] == generation_params[:2] == (1, 2)
    assert (context_params.row_stride, generation_params.row_stride) == (1, 2)

    sampler._slot_params.admit(
        batch, torch.tensor([0, 1], dtype=torch.int64, device="cuda"))
    groups = sampler._group_requests(batch, [0, 1])
    assert [g.req_indices for g in groups] == [[0], [1]]
    for group in groups:
        BeamSearchStep.from_params(group.beam_params,
                                   torch.device("cuda"),
                                   return_probs=False)


def test_beam_histories_follow_beam_reordering() -> None:
    """Mid-flight histories are the beams' hypotheses, not the per-slot appends.

    Each step is applied to the store the way a beam-search step leaves it:
    every slot writes its token to original_tokens at the step's position, and
    cache_indirection takes the row of the slot's predecessor plus a pointer to
    itself at that position.
    """
    test_params = GeneralTestParams()
    sampler = create_default_sampler(test_params)
    store = sampler.store.beam_search_store
    assert store is not None
    A, B, C, D, E, F, G, H, K, L, M, N = range(100, 112)

    def apply_steps(slot: int, prompt_len: int,
                    steps: list[tuple[list[int], list[int]]]) -> None:
        for step, (tokens, predecessors) in enumerate(steps):
            position = prompt_len + step
            store.original_tokens[slot, :len(tokens),
                                  position] = torch.tensor(tokens,
                                                           dtype=torch.int32)
            rows = store.cache_indirection[slot,
                                           predecessors, :position].clone()
            store.cache_indirection[slot, :len(tokens), :position] = rows
            store.cache_indirection[slot, :len(tokens),
                                    position] = torch.arange(len(tokens),
                                                             dtype=torch.int32)

    def stub_request(slot: int, prompt_len: int, num_tokens: int) -> LlmRequest:
        # Only the attributes start_beam_histories reads.
        return cast(
            LlmRequest,
            types.SimpleNamespace(
                py_seq_slot=slot,
                py_prompt_len=prompt_len,
                max_beam_num_tokens=num_tokens,
                get_beam_width_by_iter=lambda for_next_iteration=False: 2,
            ))

    # Issue #19902: both survivors of step 1 descend from the second step-0
    # candidate, so slot 0's appended list [A, C] was never a hypothesis.
    apply_steps(4, 5, [([A, B], [0, 0]), ([C, D], [1, 1])])
    # A swap, then both survivors descend from slot 0; a shorter prompt in a
    # different slot also checks the per-request offsets of the batched gather.
    apply_steps(1, 3, [([E, F], [0, 0]), ([G, H], [1, 0]), ([K, L], [0, 0])])
    # A much longer prompt with a single generated token: the copy should
    # cover each request's generated tokens, not the gap between prompt lengths.
    apply_steps(2, 100, [([M, N], [0, 0])])

    # The requests are narrower than the store. The rows above their width
    # are never written by a step, so fill them with values no live row holds
    # and check that the gather neither reads them as indices nor returns them.
    max_beam_width = store.cache_indirection.size(1)
    assert max_beam_width > 2
    store.cache_indirection[[4, 1, 2], 2:, :] = 10**6
    store.original_tokens[[4, 1, 2], 2:, :] = -1

    pending = sampler.start_beam_histories([
        stub_request(4, 5, 7),
        stub_request(1, 3, 6),
        stub_request(2, 100, 101)
    ])
    assert pending.paths is not None
    assert pending.paths.size(2) == 3  # The most tokens any request generated.
    histories = pending.wait()

    assert histories == [[[B, C], [B, D]], [[F, G, K], [F, G, L]], [[M], [N]]]


###########################################################################
# CPU-only unit tests: selected by CPU CI with -m cpu_only.
# GPU CI excludes these with -m "not cpu_only".
###########################################################################


@pytest.mark.cpu_only
def test_beam_search_cba_reorders_cache_indirection() -> None:
    """Swap parents in one request and reuse a parent in another."""
    m = _make_cba_metadata(max_batch=3,
                           K=2,
                           attn_len=4,
                           snap_len=3,
                           seq_len=3,
                           prompt_len=1,
                           end_id=3,
                           batch=2)
    m.seq_slots = torch.tensor([2, 0])
    m.seq_lens[1] = 2
    m.cache_indirection[2, :, :3] = torch.tensor([[0, 1, 0], [0, 0, 1]])
    m.cache_indirection[0, :, :2] = torch.tensor([[0, 0], [0, 1]])

    # The two best tokens differ by 1.0 in every row. Only in slot 0
    # does the better parent's lead exceed that gap.
    m.cum_log_probs[2] = torch.tensor([-1.0, -0.5])
    m.cum_log_probs[0] = torch.tensor([-4.0, -0.5])
    beam_search_sampling_batch_cba(
        logits=torch.tensor([[4., 3., 0., -10.]]).repeat(4, 1),
        beam_width_in=2,
        beam_width_out=2,
        beam_search_args=m,
        temperature=None,
        early_stopping=0,
        return_probs=False,
    )

    assert m.cache_indirection[2].tolist() == [[0, 0, 1, 0], [0, 1, 0, 1]]
    assert m.cache_indirection[0, :, :3].tolist() == [[0, 1, 0], [0, 1, 1]]
    assert (m.cache_indirection[1] == _UNWRITTEN_INT).all()


@pytest.mark.cpu_only
@pytest.mark.parametrize("params_as_tensors", [False, True])
@pytest.mark.parametrize(
    "length_penalty,diversity_rate",
    [(0.5, 0.0), (2.0, 2.0), (0.0, 0.5)],
)
def test_beam_candidate_topk_equivalence(length_penalty, diversity_rate,
                                         params_as_tensors) -> None:
    """The two-stage op must match naive full-matrix adjustment + flat topk
    for length penalty, diversity, and their combination."""
    from tensorrt_llm._torch.pyexecutor.sampler.beam_search import \
        beam_candidate_topk

    torch.manual_seed(7)
    batch_size, beam_width_in, beam_width_out, vocab_size = 5, 4, 4, 1000
    logprobs = -torch.rand((batch_size, beam_width_in, vocab_size)) * 20.0
    # emulate a finished beam row: -inf everywhere except a frozen entry
    logprobs[0, 1, :] = float("-inf")
    logprobs[0, 1, 0] = -1.5
    cand_gen_lengths = torch.randint(1,
                                     30, (batch_size, beam_width_in),
                                     dtype=torch.int32)

    def as_param(value):
        if value == 0.0:
            return None
        if params_as_tensors:
            return value * torch.linspace(0.5, 1.5, batch_size)
        return value

    length_penalties = as_param(length_penalty)
    diversity_rates = as_param(diversity_rate)
    sorted_logprobs, predecessor_beams, tokens = beam_candidate_topk(
        logprobs,
        beam_width_out=beam_width_out,
        length_penalty=length_penalties,
        cand_gen_lengths=cand_gen_lengths if length_penalty else None,
        diversity_rate=diversity_rates,
    )

    # Naive reference: adjust the full candidate matrix, flat topk.
    adjusted = logprobs.clone()
    for row in range(batch_size):
        if diversity_rate:
            rate = diversity_rates[row] if params_as_tensors else diversity_rates
            adjusted[row] += rate * torch.arange(
                beam_width_in, dtype=logprobs.dtype).view(-1, 1)
        if length_penalty:
            penalty = length_penalties[
                row] if params_as_tensors else length_penalties
            factor = cand_gen_lengths[row].float().pow(penalty)
            adjusted[row] /= factor.unsqueeze(-1)
    _, ref_indices = torch.topk(adjusted.view(batch_size, -1),
                                k=beam_width_out,
                                sorted=True,
                                dim=-1)
    ref_logprobs = logprobs.view(batch_size, -1).gather(1, ref_indices)

    torch.testing.assert_close(sorted_logprobs, ref_logprobs)
    torch.testing.assert_close(predecessor_beams,
                               (ref_indices // vocab_size).to(torch.int32))
    torch.testing.assert_close(tokens,
                               (ref_indices % vocab_size).to(torch.int32))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "beam_width_array, expected",
    [
        # Index is (iteration - 1), clamped at both ends.
        ([2, 3, 4], [2, 2, 3, 4]),
        ([2, 2, 4], [2, 2, 2, 4]),
        ([4, 4, 4], [4, 4, 4, 4]),
    ],
    ids=["widening", "flat_then_widening", "constant"],
)
def test_vbws_beam_width_by_iter_follows_array(beam_width_array: list[int],
                                               expected: list[int]) -> None:
    """Python and C++ widths follow the schedule and clamp past its end."""
    request = make_beam_request(beam_width_array)
    # Explicit expected prefixes cover the context step and every width change;
    # subsequent steps must keep the last width in both implementations.
    expected_widths = expected + [expected[-1]] * 8
    for iteration, width in enumerate(expected_widths[:-1]):
        set_beam_iteration(request, iteration)
        next_width = expected_widths[iteration + 1]
        assert request.get_beam_width_by_iter() == width
        assert CppLlmRequest.get_beam_width_by_iter(request, False) == width
        assert request.get_beam_width_by_iter(
            for_next_iteration=True) == next_width
        assert CppLlmRequest.get_beam_width_by_iter(request, True) == next_width

    if len(set(beam_width_array)) == 1:
        fixed = make_beam_request(None, max_beam_width=beam_width_array[0])
        for iteration in range(len(expected_widths)):
            set_beam_iteration(request, iteration)
            set_beam_iteration(fixed, iteration)
            for next_iteration in (False, True):
                assert request.get_beam_width_by_iter(
                    for_next_iteration=next_iteration
                ) == fixed.get_beam_width_by_iter(
                    for_next_iteration=next_iteration)


@pytest.mark.cpu_only
def test_vbws_width_follows_python_iter_when_response_handling_lags() -> None:
    """The width schedule tracks the counter the sampling loop advances.

    Under the overlap scheduler the sampler advances ``py_decoding_iter`` in
    ``_update_requests`` and ``_handle_responses`` copies it into
    ``decoding_iter`` later in the same iteration, so between the two the
    C++-backed counter trails by one step. Indexing the schedule with it made a
    widening run repeat a width: beam_width_array=[2, 3, 4] sampled
    1 -> 2, 2 -> 2, 2 -> 3 instead of 1 -> 2, 2 -> 3, 3 -> 4, ending one width
    short of what was asked for
    (test_beam_search_vbws_widening_terminal_step).
    """
    request = make_beam_request([2, 3, 4])
    # Iteration index 0..3 through a three-entry array, clamped past its end.
    expected_in = [2, 2, 3, 4]
    expected_out = [2, 3, 4, 4]
    for py_iteration in range(len(expected_in)):
        request.py_decoding_iter = py_iteration
        # Response handling has not caught up with the sampler yet.
        request.decoding_iter = max(py_iteration - 1, 0)
        assert request.get_beam_width_by_iter() == expected_in[py_iteration]
        assert request.get_beam_width_by_iter(
            for_next_iteration=True) == expected_out[py_iteration]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "beam_width_array, accepted",
    [
        ([2, 3, 4], True),
        ([4, 4, 4], True),
        ([2, 2, 4], True),
        ([4, 3, 2], False),
        ([2, 4, 3], False),
    ],
)
def test_vbws_rejects_decreasing_beam_width_array(beam_width_array: list[int],
                                                  accepted: bool) -> None:
    """Only non-decreasing beam_width_array values are supported.

    The documented VBWS semantics only cover widening (see getBeamWidthByIter
    in llmRequest.h), and both samplers depend on it: a step writes the leading
    beam_width_out rows of the beam state while finalize reads py_beam_width
    (the array maximum) of them, so a narrowing array would return beams whose
    ancestry and cumulative log-probs are left over from an earlier, wider
    step. Reject at admission instead of emitting silently stale beams.
    """

    request = make_beam_request(beam_width_array)
    # The request itself is still constructible; admission is what rejects it,
    # and py_beam_width is the array maximum either way.
    assert request.py_beam_width == max(beam_width_array)

    # Exercise the real beam admission checks with unrelated cache, transport,
    # token-range, sampler, model, and budget validation disabled in the
    # executor stub.
    executor = types.SimpleNamespace(
        _is_kv_manager_v2=True,
        max_beam_width=request.py_beam_width,
        kv_cache_manager=types.SimpleNamespace(
            validate_completion_capacity=Mock()),
        kv_cache_transceiver=None,
        _configure_csa2_remote_tail=lambda _request: None,
        _validate_token_id_range=lambda _request: None,
        sampler=types.SimpleNamespace(validate_request=lambda _request: None),
        model_engine=types.SimpleNamespace(model=None),
        _validate_request_budget=lambda _request: None,
        _validate_embedding_bias=lambda _request: None,
    )
    validate = functools.partial(
        PyExecutor._validate_request,
        executor,  # type: ignore[arg-type]  # minimal executor stub
    )

    if accepted:
        validate(request)
    else:
        with pytest.raises(ValueError, match="decreases"):
            validate(request)


@pytest.mark.cpu_only
def test_gather_beam_path_follows_cache_indirection() -> None:
    """Beam ancestry is reconstructed by following cache_indirection.

    Where C++ walks parent pointers back one step at a time, the Python side
    keeps cache_indirection as an already-flattened ancestry table and
    reconstructs a beam's tokens with a single gather. This pins that gather,
    which both finalization paths share.

    NB: this used to drive _prepare_beam_history end to end. That is now the
    CBA path, which merges the finished-candidate pool into the active beams
    and reorders the result by normalized score, so a per-beam expectation
    computed from cache_indirection alone no longer describes its output. The
    merge and ordering are covered by
    test_cba_finalize_merges_pool_and_orders_by_score below.
    """

    beam_width = 3
    num_generated_tokens = 5

    torch.manual_seed(42)
    # current_path[beam, t] is the token beam `beam` held at position t before
    # correction; cache_indirection[beam, t] names the beam it descended from
    # at that position.
    current_path = torch.randint(0,
                                 100, (beam_width, num_generated_tokens),
                                 dtype=torch.int32,
                                 device="cpu")
    cache_indirection = torch.randint(0,
                                      beam_width,
                                      (beam_width, num_generated_tokens),
                                      dtype=torch.int64,
                                      device="cpu")

    corrected = _gather_beam_path(current_path=current_path,
                                  cache_indirection=cache_indirection)

    expected = torch.zeros_like(current_path)
    for beam in range(beam_width):
        for t in range(num_generated_tokens):
            expected[beam, t] = current_path[cache_indirection[beam, t], t]
    torch.testing.assert_close(corrected, expected)

    # An identity table must leave every beam untouched.
    identity = (torch.arange(beam_width, device="cpu", dtype=torch.int64).view(
        -1, 1).expand(-1, num_generated_tokens).contiguous())
    torch.testing.assert_close(
        _gather_beam_path(current_path=current_path,
                          cache_indirection=identity), current_path)


@pytest.mark.cpu_only
def test_cba_finalize_merges_pool_and_orders_by_score() -> None:
    """CBA finalization ranks pool entries against the live beams.

    _prepare_beam_history_cba concatenates the finished-candidate pool with
    the active beams, orders the union by normalized score and emits the top
    num_beams. Pool entries carry their own (shorter) length and are padded to
    the output width; active beams contribute the full generated window. This
    pins that selection, which the plain ancestry gather in
    test_gather_beam_path_follows_cache_indirection does not cover.
    """
    num_beams = 3
    num_generated = 4
    pad = BEAM_SEARCH_PAD_TOKEN

    request = make_beam_request(None, max_beam_width=num_beams)
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.py_decoding_iter = num_generated
    request.decoding_iter = num_generated
    request.py_seq_slot = 0
    prompt_len = request.py_prompt_len
    # num_generated_tokens is derived from the request's token count, so give
    # it the generated tokens the beam state below describes. The last token
    # of the step is not added yet, hence num_generated - 1.
    request.set_generated_tokens([[0] * (num_generated - 1)] * num_beams)

    total = prompt_len + num_generated
    # Active beams already gathered over their generated window [0, num_generated).
    active_tokens = torch.tensor(
        [[[31, 32, 33, 34], [41, 42, 43, 44], [51, 52, 53, 54]]],
        dtype=torch.int32)

    # Pool: entry 0 outranks every live beam, entry 1 sits between them,
    # entry 2 is an unused (-inf) slot that must never be selected.
    cba_tokens = torch.full((1, num_beams, total), pad, dtype=torch.int32)
    cba_tokens[0, 0, :2] = torch.tensor([11, 12], dtype=torch.int32)
    cba_tokens[0, 1, :3] = torch.tensor([21, 22, 23], dtype=torch.int32)

    cba_group = CBAGroupHost(
        pos={0: 0},
        should_stop=torch.tensor([True]),
        active_tokens=active_tokens,
        cum=torch.tensor([[7.0, 5.0, 3.0]]),
        cba_tokens=cba_tokens,
        cba_cum=torch.tensor([[90.0, 6.0, 0.0]]),
        cba_normed=torch.tensor([[90.0, 6.0, float("-inf")]]),
        cba_lengths=torch.tensor([[2, 3, 0]], dtype=torch.int32),
        active_log_probs=None,
        cba_log_probs=None,
    )

    builder = _prepare_beam_history_cba(request, cba_group=cba_group)
    assert builder is not None
    history = builder()
    assert history is not None

    # Ranking over the union: pool0=90 > active0=7 > pool1=6, so the second
    # pool entry and the two weaker live beams drop out.
    torch.testing.assert_close(
        history.tokens,
        torch.tensor(
            [
                [11, 12, pad, pad],  # pool entry, padded past its length
                [31, 32, 33, 34],  # best live beam, full window
                [21, 22, 23, pad],  # next pool entry
            ],
            dtype=torch.int32,
        ),
    )
    assert history.cum_logprobs is not None
    torch.testing.assert_close(history.cum_logprobs,
                               torch.tensor([90.0, 7.0, 6.0]))


@pytest.mark.cpu_only
def test_cba_finalize_collects_beams_a_widening_step_produced() -> None:
    """CBA finalization reads the width the step produced, not its input width.

    A VBWS run whose last step widens (3 -> 4 here) leaves four live beams in
    the snapshot being finalized. Slicing that snapshot with the step's input
    width keeps only three of them, so the fourth output beam stays padded and
    reaches the caller as an empty sequence: with beam_width_array=[16, 32,
    100] and max_tokens=3 that is 84 of the 100 requested outputs.

    Both iteration counters are set to the same value, the state the
    non-overlap loop is in, so this pins the finalize width on its own rather
    than through the width schedule.
    """
    beam_width_array = [2, 3, 4]
    num_beams = max(beam_width_array)  # the requested output beams
    num_generated = len(beam_width_array)  # the run ends on the widening step
    pad = BEAM_SEARCH_PAD_TOKEN

    request = make_beam_request(beam_width_array, max_beam_width=num_beams)
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    # The last step is the third one: it starts from 3 beams and produces 4.
    request.py_decoding_iter = num_generated - 1
    request.decoding_iter = num_generated - 1
    request.py_seq_slot = 0
    prompt_len = request.py_prompt_len
    # num_generated_tokens is derived from the request's token count, so give it
    # the generated tokens the beam state below describes. The last token of
    # the step is not added yet, hence num_generated - 1.
    request.set_generated_tokens([[0] * (num_generated - 1)] * num_beams)
    assert request.get_beam_width_by_iter() == num_beams - 1
    assert request.get_beam_width_by_iter(for_next_iteration=True) == num_beams

    total = prompt_len + num_generated
    active_tokens = [[31, 32, 33], [41, 42, 43], [51, 52, 53], [61, 62, 63]]

    # An empty pool: every output beam has to come from the live ones.
    cba_group = CBAGroupHost(
        pos={0: 0},
        should_stop=torch.tensor([True]),
        active_tokens=torch.tensor([active_tokens], dtype=torch.int32),
        cum=torch.tensor([[4.0, 3.0, 2.0, 1.0]]),
        cba_tokens=torch.full((1, num_beams, total), pad, dtype=torch.int32),
        cba_cum=torch.zeros((1, num_beams)),
        cba_normed=torch.full((1, num_beams), float("-inf")),
        cba_lengths=torch.zeros((1, num_beams), dtype=torch.int32),
        active_log_probs=None,
        cba_log_probs=None,
    )

    builder = _prepare_beam_history_cba(request, cba_group=cba_group)
    assert builder is not None
    history = builder()
    assert history is not None

    torch.testing.assert_close(history.tokens,
                               torch.tensor(active_tokens, dtype=torch.int32))
    assert (history.tokens != pad).all(), (
        "a finalized beam is still padded, so the beams the widening step "
        f"added were dropped: {history.tokens.tolist()}")
    assert history.cum_logprobs is not None
    torch.testing.assert_close(history.cum_logprobs,
                               torch.tensor([4.0, 3.0, 2.0, 1.0]))


def _reference_assemble_final_beams(
    order,
    all_normed,
    pool_width,
    width,
    num_generated_tokens,
    cba_tokens,
    cba_lengths,
    cba_cum,
    active_path,
    active_cum,
    cba_log_probs,
    active_lp_path,
):
    """Per-beam loop the vectorized _assemble_final_beams replaces."""
    num_beams = order.size(0)
    tokens = torch.full((num_beams, width),
                        BEAM_SEARCH_PAD_TOKEN,
                        dtype=torch.int32)
    cum_logprobs = torch.zeros((num_beams, ), dtype=torch.float32)
    log_probs = None
    if cba_log_probs is not None:
        log_probs = torch.zeros((num_beams, width), dtype=torch.float32)
    for out_idx, merged_idx in enumerate(order.tolist()):
        if not torch.isfinite(all_normed[merged_idx]):
            continue
        if merged_idx < pool_width:
            entry_len = int(cba_lengths[merged_idx].item())
            tokens[out_idx, :entry_len] = cba_tokens[merged_idx, :entry_len]
            cum_logprobs[out_idx] = cba_cum[merged_idx]
            if log_probs is not None:
                log_probs[out_idx, :entry_len] = cba_log_probs[
                    merged_idx, :entry_len]
        else:
            active_idx = merged_idx - pool_width
            tokens[out_idx, :num_generated_tokens] = active_path[active_idx]
            cum_logprobs[out_idx] = active_cum[active_idx]
            if log_probs is not None:
                log_probs[
                    out_idx, :num_generated_tokens] = active_lp_path[active_idx]
    return tokens, cum_logprobs, log_probs


@pytest.mark.cpu_only
@pytest.mark.parametrize("with_log_probs", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_assemble_final_beams_matches_reference(seed, with_log_probs) -> None:
    """The vectorized final-beam assembly reproduces the per-beam loop.

    Random pools mix finished entries of varying length, unused (-inf) pool
    slots and live beams (some harvested to -inf), including the under-filled
    case where fewer finite candidates exist than output beams so some rows
    must stay padded.
    """
    gen = torch.Generator().manual_seed(seed)
    pool_width = int(torch.randint(1, 6, (1, ), generator=gen))
    active_width = int(torch.randint(1, 6, (1, ), generator=gen))
    num_generated = int(torch.randint(1, 5, (1, ), generator=gen))
    snap_width = num_generated + int(torch.randint(0, 3, (1, ), generator=gen))
    num_beams = int(
        torch.randint(1, pool_width + active_width + 1, (1, ), generator=gen))

    cba_lengths = torch.randint(0,
                                snap_width + 1, (pool_width, ),
                                generator=gen).to(torch.int32)
    cba_normed = torch.randn(pool_width, generator=gen)
    cba_normed[cba_lengths == 0] = float("-inf")
    cba_cum = torch.randn(pool_width, generator=gen)
    cba_tokens = torch.randint(0, 1000, (pool_width, snap_width),
                               generator=gen).to(torch.int32)
    active_path = torch.randint(0,
                                1000, (active_width, num_generated),
                                generator=gen).to(torch.int32)
    active_cum = torch.randn(active_width, generator=gen)
    active_cum[torch.rand(active_width, generator=gen) < 0.5] = float("-inf")
    all_normed = torch.cat([cba_normed, active_cum])
    order = torch.argsort(all_normed, descending=True)[:num_beams]
    width = max(num_generated, int(cba_lengths.max().item()))

    cba_log_probs = active_lp_path = None
    if with_log_probs:
        cba_log_probs = torch.randn(pool_width, snap_width, generator=gen)
        active_lp_path = torch.randn(active_width, num_generated, generator=gen)

    kwargs = dict(
        order=order,
        all_normed=all_normed,
        pool_width=pool_width,
        width=width,
        num_generated_tokens=num_generated,
        cba_tokens=cba_tokens,
        cba_lengths=cba_lengths,
        cba_cum=cba_cum,
        active_path=active_path,
        active_cum=active_cum,
        cba_log_probs=cba_log_probs,
        active_lp_path=active_lp_path,
    )
    tokens, cum, lps = _assemble_final_beams(**kwargs)  # type: ignore
    ref_tokens, ref_cum, ref_lps = _reference_assemble_final_beams(**kwargs)
    torch.testing.assert_close(tokens, ref_tokens)
    torch.testing.assert_close(cum, ref_cum)
    if with_log_probs:
        torch.testing.assert_close(lps, ref_lps)
    else:
        assert lps is None and ref_lps is None


@pytest.mark.cpu_only
def test_cba_group_host_gathers_generated_window_independent_of_prompt_spread(
) -> None:
    """prepare_cba_group_host D2H scales with max_generated, not prompt spread.

    With a short-prompt request and a long-prompt request in the same batch,
    the per-step snapshot gathers each request's own generated window on device
    through cache_indirection so column 0 is always the first generated token
    and the transferred width is max_generated rather than
    (max_prompt + max_generated - min_prompt).
    """
    num_beams = 2
    max_seq_len = 256
    short_prompt, long_prompt = 3, 200
    short_gen, long_gen = 3, 2

    def _make_req(req_id: int, slot: int, prompt_len: int, gen_len: int,
                  return_log_probs: bool) -> LlmRequest:
        sp = SamplingParams(n=num_beams,
                            best_of=num_beams,
                            use_beam_search=True,
                            logprobs=0 if return_log_probs else None)
        req = LlmRequest(
            request_id=req_id,
            seq_slot=slot,
            max_new_tokens=16,
            input_tokens=list(range(1, prompt_len + 1)),
            end_id=-1,
            sampling_config=SamplingConfig(sp._get_sampling_config()),
            is_streaming=False,
            return_log_probs=return_log_probs,
        )
        req.state = LlmRequestState.GENERATION_IN_PROGRESS
        req.py_decoding_iter = gen_len
        req.decoding_iter = gen_len
        req.set_generated_tokens([[0] * (gen_len - 1)] * num_beams)
        return req

    req_short = _make_req(0, 0, short_prompt, short_gen, return_log_probs=True)
    req_long = _make_req(1, 1, long_prompt, long_gen, return_log_probs=False)

    store = BeamSearchStore.create(
        cache_indirection_shape=(2, num_beams, max_seq_len),
        max_num_sequences=2,
        max_beam_width=num_beams,
        device="cpu",
    )
    cba = store.ensure_cba()

    store.cache_indirection.zero_()
    store.original_tokens.zero_()
    cba.original_log_probs.zero_()
    cba.cba_tokens.fill_(BEAM_SEARCH_PAD_TOKEN)
    cba.cba_cum_log_probs.zero_()
    cba.cba_normed_scores.fill_(float("-inf"))
    cba.cba_lengths.zero_()
    store.first_finish_reasons.fill_(FinishReason.LENGTH.value)

    # Slot 0 (short prompt): non-identity ancestry swaps beams at pos 0..1.
    store.cache_indirection[0, 0, short_prompt:short_prompt +
                            short_gen] = torch.tensor([1, 1, 0],
                                                      dtype=torch.int32)
    store.cache_indirection[0, 1, short_prompt:short_prompt +
                            short_gen] = torch.tensor([0, 0, 1],
                                                      dtype=torch.int32)
    store.original_tokens[0, :,
                          short_prompt:short_prompt + short_gen] = torch.tensor(
                              [[10, 11, 12], [20, 21, 22]], dtype=torch.int32)
    cba.original_log_probs[0, :, short_prompt:short_prompt +
                           short_gen] = torch.tensor([[-0.1, -0.2, -0.3],
                                                      [-0.4, -0.5, -0.6]])
    store.cum_log_probs[0] = torch.tensor([-1.0, -2.0])

    # Slot 1 (long prompt): identity ancestry at offset 200.
    store.cache_indirection[1, 0, long_prompt:long_prompt +
                            long_gen] = torch.tensor([0, 0], dtype=torch.int32)
    store.cache_indirection[1, 1, long_prompt:long_prompt +
                            long_gen] = torch.tensor([1, 1], dtype=torch.int32)
    store.original_tokens[1, :, long_prompt:long_prompt +
                          long_gen] = torch.tensor([[31, 32], [41, 42]],
                                                   dtype=torch.int32)
    store.cum_log_probs[1] = torch.tensor([-0.5, -1.5])

    copied_tensors: list[torch.Tensor] = []

    def _copy_to_host(t: torch.Tensor) -> torch.Tensor:
        copied_tensors.append(t)
        return t.clone()

    handler = BeamSearchHandler(
        store=store,
        max_seq_len=max_seq_len,
        max_num_sequences=2,
        use_speculative_d2h=False,
        has_multi_token_stop_words=lambda _r: False,
        copy_to_host=_copy_to_host,
        make_side_stream_copier=nullcontext,
    )
    cba_group = handler.prepare_cba_group_host(
        [req_short, req_long],
        store.first_finish_reasons,
        _copy_to_host,
    )
    assert cba_group is not None
    # Active-beam D2H width is max_generated (3), not long_prompt + long_gen - short_prompt (199);
    # CBA snapshot width is snap_width = max_generated + 1 (4).
    assert cba_group.active_tokens.shape == (2, num_beams, short_gen)
    assert cba_group.active_log_probs is not None
    assert cba_group.active_log_probs.shape == (2, num_beams, short_gen)
    copied_3d_widths = sorted(t.shape[-1] for t in copied_tensors
                              if t.ndim == 3)
    assert copied_3d_widths == [
        short_gen, short_gen, short_gen + 1, short_gen + 1
    ]

    b_short = _prepare_beam_history_cba(req_short, cba_group=cba_group)
    b_long = _prepare_beam_history_cba(req_long, cba_group=cba_group)
    assert b_short is not None and b_long is not None
    h_short = b_short()
    h_long = b_long()
    assert h_short is not None and h_long is not None
    torch.testing.assert_close(
        h_short.tokens,
        torch.tensor([[20, 21, 12], [10, 11, 22]], dtype=torch.int32))
    assert h_short.logprobs is not None
    torch.testing.assert_close(
        h_short.logprobs.squeeze(-1),
        torch.tensor([[-0.4, -0.5, -0.3], [-0.1, -0.2, -0.6]]))
    torch.testing.assert_close(
        h_long.tokens, torch.tensor([[31, 32], [41, 42]], dtype=torch.int32))
    assert h_long.logprobs is None
    assert h_long.logprobs_indices is None

    # Context-only requests never finalize on the context server, so
    # prepare_beam_histories must skip all D2H copies for them, and in a mixed
    # batch skipped requests keep their None slot aligned with eligible ones.
    copied_tensors.clear()
    ctx_only = _make_req(2, 0, long_prompt, 1, return_log_probs=False)
    ctx_only_stub = types.SimpleNamespace(
        py_beam_width=ctx_only.py_beam_width,
        is_context_only_request=True,
    )
    builders, side_event, snapshot_deferred = handler.prepare_beam_histories(
        [cast(LlmRequest, ctx_only_stub)],
        store.first_finish_reasons,
    )
    assert builders == [None]
    assert side_event is None
    assert not snapshot_deferred
    assert copied_tensors == []

    mixed_builders, mixed_side_event, mixed_snapshot_deferred = handler.prepare_beam_histories(
        [cast(LlmRequest, ctx_only_stub), req_long],
        store.first_finish_reasons,
    )
    assert len(mixed_builders) == 2
    assert mixed_side_event is None
    assert not mixed_snapshot_deferred
    assert mixed_builders[0] is None
    assert mixed_builders[1] is not None
    h_mixed = mixed_builders[1]()
    assert h_mixed is not None
    torch.testing.assert_close(
        h_mixed.tokens, torch.tensor([[31, 32], [41, 42]], dtype=torch.int32))


def _beam_params(
    *,
    early_stopping: BeamSearchEarlyStop,
    beam_width_in: int = 2,
    beam_width_out: int = 2,
    temperature: float = 1.0,
    length_penalty: float = 0.0,
    diversity_rate: float = 0.0,
) -> BeamSearchParams:
    return BeamSearchParams(
        beam_width_in=beam_width_in,
        beam_width_out=beam_width_out,
        row_stride=beam_width_in,
        temperature=temperature,
        length_penalty=length_penalty,
        diversity_rate=diversity_rate,
        early_stopping=early_stopping,
    )


@pytest.mark.cpu_only
def test_beam_step_from_params() -> None:
    for early_stopping in BeamSearchEarlyStop:
        step = BeamSearchStep.from_params(
            [_beam_params(early_stopping=early_stopping)],
            torch.device("cpu"),
            return_probs=False)
        assert step._beam_width_in == step._beam_width_out == 2
        assert step._early_stopping is early_stopping
        assert step._length_penalty is None
        assert step._diversity_rate is None
    step = BeamSearchStep.from_params(
        [
            _beam_params(early_stopping=BeamSearchEarlyStop.NEVER,
                         length_penalty=1.5,
                         diversity_rate=0.5)
        ],
        torch.device("cpu"),
        return_probs=False,
    )
    torch.testing.assert_close(step._length_penalty, torch.tensor([1.5]))
    torch.testing.assert_close(step._diversity_rate, torch.tensor([0.5]))


@pytest.mark.cpu_only
def test_beam_step_rejects_mixed_row_stride() -> None:
    params = _beam_params(early_stopping=BeamSearchEarlyStop.FALSE)
    with pytest.raises(ValueError):
        BeamSearchStep.from_params(
            [params, params._replace(row_stride=params.row_stride + 1)],
            torch.device("cpu"),
            return_probs=False,
        )


@pytest.mark.cpu_only
def test_finalize_beam_trims_padding() -> None:
    request = make_beam_request(None, max_beam_width=3)
    prompt = [1, 2, 3]
    tokens = torch.tensor([[10, 11, 12], [20, 21, 22], [30, 31, 32]],
                          dtype=torch.int32)
    request.py_return_log_probs = False
    for padded in (False, True):
        if padded:
            tokens[0, 1:] = BEAM_SEARCH_PAD_TOKEN
        finalize_beam(request, BeamHistory(tokens=tokens))
        expected = [[10] if padded else [10, 11, 12], [20, 21, 22],
                    [30, 31, 32]]
        assert request.get_tokens() == [prompt + row for row in expected]


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_beam_search", [False, None])
def test_use_beam_search_disabled_rejects_multiple_returns(
        use_beam_search: bool | None) -> None:
    params = dict(max_tokens=8, n=1, best_of=4, end_id=-1)
    if use_beam_search is not None:
        params["use_beam_search"] = use_beam_search
    with pytest.raises(
            ValueError,
            match=
            "Greedy decoding in the LLM API does not allow multiple returns"):
        SamplingParams(**params)


if __name__ == "__main__":
    pytest.main([__file__])
