# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def _ids(n=1000):
    return np.arange(n, dtype=np.int32) * 7 % 129000


@pytest.mark.parametrize("as_tensor", [False, True])
def test_flat_array_prompt_is_kept_as_int32_buffer(as_tensor):
    ids = _ids()
    prompt = torch.from_numpy(ids.copy()) if as_tensor else ids
    req = GenerationRequest(prompt_token_ids=prompt, sampling_params=SamplingParams(max_tokens=1))
    assert req.__dict__["_prompt_token_ids"] is None
    buf = req.__dict__["_prompt_token_ids_i32"]
    assert buf.dtype == np.int32 and buf.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(buf, ids)


def test_flat_array_prompt_round_trips_through_pickle_without_a_list():
    ids = _ids()
    req = GenerationRequest(prompt_token_ids=ids, sampling_params=SamplingParams(max_tokens=1))
    state = req.__getstate__()
    tag, raw = state["_prompt_token_ids"]
    assert tag == GenerationRequest._I32
    assert raw == ids.tobytes()
    clone = pickle.loads(pickle.dumps(req))
    assert clone.__dict__["_prompt_token_ids"] is None
    np.testing.assert_array_equal(clone.__dict__["_prompt_token_ids_i32"], ids)
    assert clone.prompt_token_ids == ids.tolist()


def test_array_prompt_is_snapshotted_at_construction():
    ids = _ids()
    req = GenerationRequest(prompt_token_ids=ids, sampling_params=SamplingParams(max_tokens=1))
    ids[:] = 0
    np.testing.assert_array_equal(req.__dict__["_prompt_token_ids_i32"], _ids())
    assert req.prompt_token_ids == _ids().tolist()


def test_list_and_2d_array_prompts_are_unchanged():
    req = GenerationRequest(
        prompt_token_ids=[3, 4, 5], sampling_params=SamplingParams(max_tokens=1)
    )
    assert req.prompt_token_ids == [3, 4, 5]
    two_d = np.array([[1, 2], [3, 4]], dtype=np.int32)
    req = GenerationRequest(prompt_token_ids=two_d, sampling_params=SamplingParams(max_tokens=1))
    assert req.prompt_token_ids == [[1, 2], [3, 4]]


def test_replacing_the_prompt_drops_the_int32_buffer():
    req = GenerationRequest(prompt_token_ids=_ids(), sampling_params=SamplingParams(max_tokens=1))
    req.prompt_token_ids = [6, 7, 8]
    assert req.__dict__["_prompt_token_ids_i32"] is None
    assert req.prompt_token_ids == [6, 7, 8]
    clone = pickle.loads(pickle.dumps(req))
    assert clone.prompt_token_ids == [6, 7, 8]
    np.testing.assert_array_equal(
        clone.__dict__["_prompt_token_ids_i32"], np.array([6, 7, 8], dtype=np.int32)
    )


def test_num_prompt_tokens_reads_the_int32_buffer_without_a_list():
    ids = _ids()
    req = GenerationRequest(prompt_token_ids=ids, sampling_params=SamplingParams(max_tokens=1))
    assert req.num_prompt_tokens == len(ids)
    assert req.__dict__["_prompt_token_ids"] is None
    clone = pickle.loads(pickle.dumps(req))
    assert clone.num_prompt_tokens == len(ids)
    assert clone.__dict__["_prompt_token_ids"] is None
    listed = GenerationRequest(
        prompt_token_ids=[3, 4, 5], sampling_params=SamplingParams(max_tokens=1)
    )
    assert listed.num_prompt_tokens == 3


@pytest.mark.parametrize("prompt_logprobs", [None, [-1.0, -2.0]])
def test_record_stats_counts_prompt_tokens(prompt_logprobs):
    from tensorrt_llm.llmapi.engine_client.result import CompletionOutput, GenerationResult
    from tensorrt_llm.metrics import MetricNames, RequestEventTiming

    ids = _ids()
    req = GenerationRequest(prompt_token_ids=ids, sampling_params=SamplingParams(max_tokens=4))
    result = GenerationResult(req)
    output = CompletionOutput(
        index=0, token_ids=[5, 6, 7], finish_reason="stop", prompt_logprobs=prompt_logprobs
    )
    stats = {
        RequestEventTiming.ARRIVAL_TIME: 1.0,
        RequestEventTiming.FIRST_TOKEN_TIME: 1.5,
        RequestEventTiming.LAST_TOKEN_TIME: 2.0,
    }
    result.record_stats(output, stats)
    assert result.metrics_dict[MetricNames.PROMPT_TOKENS] == len(ids)
    if prompt_logprobs is None:
        # The prompt went to the engine as an int32 buffer; counting it for the
        # metrics must not rebuild the O(ISL) list on the response path.
        assert req.__dict__["_prompt_token_ids"] is None
    else:
        # Prompt logprobs need the ids themselves, so here the list is built.
        assert MetricNames.PREFILL_PERPLEXITY in result.metrics_dict
        assert req.__dict__["_prompt_token_ids"] is not None


def test_do_tracing_reports_prompt_tokens_without_building_the_list(monkeypatch):
    import contextlib

    from tensorrt_llm.llmapi import tracing
    from tensorrt_llm.llmapi.engine_client.result import CompletionOutput, GenerationResult
    from tensorrt_llm.metrics import RequestEventTiming

    class _Span:
        def __init__(self):
            self.attributes = {}

        def set_attribute(self, key, value):
            self.attributes[key] = value

    class _Tracer:
        def __init__(self):
            self.span = _Span()

        @contextlib.contextmanager
        def start_as_current_span(self, *args, **kwargs):
            yield self.span

    tracer = _Tracer()
    monkeypatch.setattr(tracing, "global_otlp_tracer", lambda: tracer)
    ids = _ids()
    req = GenerationRequest(prompt_token_ids=ids, sampling_params=SamplingParams(max_tokens=4))
    result = GenerationResult(req)
    output = CompletionOutput(index=0, token_ids=[5, 6, 7], finish_reason="stop")
    stats = {RequestEventTiming.ARRIVAL_TIME: 1.0, RequestEventTiming.LAST_TOKEN_TIME: 2.0}
    result.record_stats(output, stats)
    result.do_tracing(output, stats)
    assert tracer.span.attributes[tracing.SpanAttributes.GEN_AI_USAGE_PROMPT_TOKENS] == len(ids)
    assert req.__dict__["_prompt_token_ids"] is None


def test_array_module_prompt_and_list_enc_tokens_round_trip():
    import array

    ids = _ids(4096)
    arr_prompt = array.array("i", ids.tolist())
    req_arr = GenerationRequest(
        prompt_token_ids=arr_prompt, sampling_params=SamplingParams(max_tokens=1)
    )
    assert req_arr.__dict__["_prompt_token_ids"] is None
    np.testing.assert_array_equal(req_arr.__dict__["_prompt_token_ids_i32"], ids)

    req_list = GenerationRequest(
        prompt_token_ids=ids.tolist(), sampling_params=SamplingParams(max_tokens=1)
    )
    tag, raw = req_list.__getstate__()["_prompt_token_ids"]
    assert tag == GenerationRequest._I32
    assert raw == ids.tobytes()
    clone = pickle.loads(pickle.dumps(req_list, protocol=pickle.HIGHEST_PROTOCOL))
    assert clone.__dict__["_prompt_token_ids"] is None
    np.testing.assert_array_equal(clone.__dict__["_prompt_token_ids_i32"], ids)


def test_context_relay_reuses_the_bytes_its_worker_got(monkeypatch: pytest.MonkeyPatch) -> None:
    """A relayed context response's base64 comes from the bytes its worker got.

    A context-only request built with keep_prompt_int32 encodes its prompt once. Its pickle sends
    those bytes to the worker, and the relay sends the same bytes, with no second conversion.
    """
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.serve.openai_server import _encode_prompt_token_ids_b64

    ids = _ids().tolist()
    req = GenerationRequest(
        prompt_token_ids=ids,
        sampling_params=SamplingParams(max_tokens=1),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
        keep_prompt_int32=True,
    )
    kept = req.__dict__["_prompt_token_ids_wire"]  # encoded once, at construction
    state = req.__getstate__()  # submitting pickles it once
    assert state["_prompt_token_ids"] == (GenerationRequest._I32, kept)
    assert state["_prompt_token_ids"][1] is kept  # the worker gets these very bytes
    assert "_prompt_token_ids_wire" not in state
    assert req._prompt_int32_bytes() is kept
    result = GenerationResult(req)
    expected = base64.b64encode(np.asarray(ids, dtype=np.int32).tobytes()).decode("ascii")
    conversions = []
    asarray = np.asarray
    monkeypatch.setattr(
        np, "asarray", lambda *args, **kwargs: conversions.append(args) or asarray(*args, **kwargs)
    )
    assert _encode_prompt_token_ids_b64(result, result.prompt_token_ids) == expected
    assert conversions == []  # the relay sends the kept bytes as they are
    # Without a request to reuse, the relay converts the response's own ids once.
    assert _encode_prompt_token_ids_b64(SimpleNamespace(), ids) == expected
    assert len(conversions) == 1


def test_context_relay_converts_the_response_ids_when_the_kept_bytes_do_not_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The relay sends a request's kept bytes only when they hold the response's number of ids.

    The request kept the bytes of a 3-id prompt, and the response's prompt has 2 ids. The relay
    converts the response's ids, once, and sends them instead.
    """
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.serve.openai_server import _encode_prompt_token_ids_b64

    req = GenerationRequest(
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=1),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
        keep_prompt_int32=True,
    )
    assert req._prompt_int32_bytes() == np.array([1, 2, 3], dtype=np.int32).tobytes()
    result = GenerationResult(req)
    conversions = []
    asarray = np.asarray
    monkeypatch.setattr(
        np, "asarray", lambda *args, **kwargs: conversions.append(args) or asarray(*args, **kwargs)
    )
    encoded = _encode_prompt_token_ids_b64(result, [8, 9])
    assert np.frombuffer(base64.b64decode(encoded), dtype=np.int32).tolist() == [8, 9]
    assert len(conversions) == 1


@pytest.mark.parametrize("prompt", ["list", "int32_array"])
def test_the_relayed_prompt_is_the_bytes_its_worker_got(prompt: str) -> None:
    """The relay reads the immutable bytes the worker gets, and a pickled copy shares them.

    A request that relays its prompt encodes it once, at construction, whether it holds a list
    or the int32 buffer it copies a flat array into. Pickling the request, or a copy of it, sends
    those same bytes and leaves the request as it was.
    """
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    ids = _ids()
    req = GenerationRequest(
        prompt_token_ids={"list": ids.tolist(), "int32_array": ids}[prompt],
        sampling_params=SamplingParams(max_tokens=1),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
        keep_prompt_int32=True,
    )
    raw = req._prompt_int32_bytes()
    assert isinstance(raw, bytes) and raw == ids.tobytes()
    before = dict(req.__dict__)
    # The proxy may pickle a copy, as it does with frontend postprocessing.
    _, sent = copy.copy(req).__getstate__()["_prompt_token_ids"]
    assert sent is raw
    _, sent = req.__getstate__()["_prompt_token_ids"]
    assert sent is raw
    assert req.__dict__.keys() == before.keys()  # pickling writes nothing to the request
    assert req._prompt_int32_bytes() is raw


def test_a_request_keeps_the_wire_encoding_only_when_asked() -> None:
    """Without the caller's ask, not even a context-only request keeps its prompt's bytes.

    It encodes its prompt only when it is pickled, keeps nothing, and gives the relay no bytes.
    A request that keeps them drops them with a new prompt.
    """
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    params = DisaggregatedParams(request_type="context_only")
    req = GenerationRequest(
        prompt_token_ids=_ids().tolist(),
        sampling_params=SamplingParams(max_tokens=1),
        disaggregated_params=params,
    )
    _, sent = req.__getstate__()["_prompt_token_ids"]
    assert sent == _ids().tobytes()
    assert "_prompt_token_ids_wire" not in req.__dict__
    assert req._prompt_int32_bytes() is None
    kept = GenerationRequest(
        prompt_token_ids=_ids().tolist(),
        sampling_params=SamplingParams(max_tokens=1),
        disaggregated_params=params,
        keep_prompt_int32=True,
    )
    kept.prompt_token_ids = [6, 7, 8]
    assert "_prompt_token_ids_wire" not in kept.__dict__
    assert kept._prompt_int32_bytes() is None
    _, sent = kept.__getstate__()["_prompt_token_ids"]
    assert sent == np.array([6, 7, 8], dtype=np.int32).tobytes()


@pytest.mark.parametrize("keep", [False, True])
def test_the_executor_passes_the_keep_flag_to_the_request(keep):
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor

    submitted = []
    executor = SimpleNamespace(
        _maybe_initialize_iteration_results=lambda: None, submit=submitted.append
    )
    GenerationExecutor.generate_async(
        executor, _ids().tolist(), SamplingParams(max_tokens=1), keep_prompt_int32=keep
    )
    (req,) = submitted
    req.__getstate__()
    assert ("_prompt_token_ids_wire" in req.__dict__) is keep


@pytest.mark.parametrize("keep", [False, True])
def test_the_llm_passes_the_keep_flag_to_the_executor(keep):
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.llmapi.llm import BaseLLM, PreprocessedInputs, RequestOutput

    received = []

    def generate_async(prompt_token_ids, **kwargs):
        received.append(kwargs)
        request = GenerationRequest(prompt_token_ids, sampling_params=kwargs["sampling_params"])
        return GenerationResult(request)

    # The real BaseLLM.generate_async on prepared token ids, in front of a fake executor.
    llm = SimpleNamespace(
        _encode_only=False,
        _executor=SimpleNamespace(is_shutdown=lambda: False, generate_async=generate_async),
        _prepare_sampling_params=lambda sampling_params: sampling_params,
        _check_arguments=lambda *args, **kwargs: None,
        args=SimpleNamespace(mm_encoder_only=False, return_perf_metrics=False),
        tokenizer=None,
        _post_processor_hook=None,
    )
    output = BaseLLM.generate_async(
        llm,
        PreprocessedInputs(prompt_token_ids=_ids().tolist()),
        SamplingParams(max_tokens=1),
        _keep_prompt_int32=keep,
    )
    (kwargs,) = received
    assert kwargs.get("keep_prompt_int32") is keep
    assert isinstance(output, RequestOutput)
