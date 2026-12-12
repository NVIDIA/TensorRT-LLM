import base64
import pickle
import warnings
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
    # Without OpenTelemetry (a dev-only dependency), tracing's fallback SpanKind has no SERVER.
    monkeypatch.setattr(tracing, "SpanKind", SimpleNamespace(SERVER="server"))
    ids = _ids()
    req = GenerationRequest(prompt_token_ids=ids, sampling_params=SamplingParams(max_tokens=4))
    result = GenerationResult(req)
    output = CompletionOutput(index=0, token_ids=[5, 6, 7], finish_reason="stop")
    stats = {RequestEventTiming.ARRIVAL_TIME: 1.0, RequestEventTiming.LAST_TOKEN_TIME: 2.0}
    result.record_stats(output, stats)
    result.do_tracing(output, stats)
    assert tracer.span.attributes[tracing.SpanAttributes.GEN_AI_USAGE_PROMPT_TOKENS] == len(ids)
    assert req.__dict__["_prompt_token_ids"] is None


def _relay(ids):
    """The generation server's view of a prompt the orchestrator relayed as base64 int32."""
    from tensorrt_llm.serve.openai_server import _decode_prompt_token_ids_b64

    return _decode_prompt_token_ids_b64(base64.b64encode(ids.tobytes()).decode("ascii"))


def test_relayed_prompt_reaches_the_wire_without_a_list():
    from tensorrt_llm.inputs.data import prompt_inputs

    ids = _ids()
    relayed = _relay(ids)
    assert relayed.dtype == np.int32
    prompt = prompt_inputs(relayed)
    assert prompt["prompt_token_ids"] is relayed
    req = GenerationRequest(
        prompt_token_ids=prompt["prompt_token_ids"], sampling_params=SamplingParams(max_tokens=1)
    )
    tag, raw = req.__getstate__()["_prompt_token_ids"]
    assert tag == GenerationRequest._I32
    assert raw == ids.tobytes()
    assert req.__dict__["_prompt_token_ids"] is None


def test_list_and_relayed_prompts_reach_the_worker_as_the_same_bytes():
    ids = _ids()
    sampling_params = SamplingParams(max_tokens=1)
    from_list = GenerationRequest(prompt_token_ids=ids.tolist(), sampling_params=sampling_params)
    from_relay = GenerationRequest(prompt_token_ids=_relay(ids), sampling_params=sampling_params)
    assert pickle.dumps(from_list) == pickle.dumps(from_relay)
    clone = pickle.loads(pickle.dumps(from_relay))
    np.testing.assert_array_equal(clone.__dict__["_prompt_token_ids_i32"], ids)


def test_server_prompt_length_does_not_build_the_list():
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.serve.openai_server import _num_prompt_tokens

    ids = _ids()
    req = GenerationRequest(
        prompt_token_ids=_relay(ids), sampling_params=SamplingParams(max_tokens=1)
    )
    result = GenerationResult(req)
    assert result._num_prompt_tokens() == len(ids)
    assert _num_prompt_tokens(result) == len(ids)
    assert req.__dict__["_prompt_token_ids"] is None
    assert _num_prompt_tokens(SimpleNamespace(prompt_token_ids=[3, 4, 5])) == 3


def test_prompt_logprobs_read_the_relayed_ids():
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult

    ids = _ids()
    req = GenerationRequest(
        prompt_token_ids=_relay(ids), sampling_params=SamplingParams(max_tokens=1)
    )
    result = GenerationResult(req)
    # Prompt logprobs pair each prompt position with its id: the list is built
    # on that first read, from the relayed int32 buffer, and kept.
    assert result.prompt_token_ids == ids.tolist()
    assert req.__dict__["_prompt_token_ids"] == ids.tolist()


def test_context_relay_reuses_the_wire_encoding(monkeypatch):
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
    state = req.__getstate__()  # submitting pickles it once
    _, raw = state["_prompt_token_ids"]
    assert "_keep_prompt_int32" not in state  # the worker gets the request as before
    assert req.__dict__["_prompt_token_ids_wire"] is raw
    result = GenerationResult(req)
    relayed = result._prompt_token_ids_int32()
    # A read-only array over those bytes: a caller cannot change the bytes the relay sends.
    assert np.shares_memory(relayed, np.frombuffer(raw, dtype=np.int32))
    assert not relayed.flags.writeable
    expected = base64.b64encode(np.asarray(ids, dtype=np.int32).tobytes()).decode("ascii")
    conversions = []
    asarray = np.asarray
    monkeypatch.setattr(
        np, "asarray", lambda *args, **kwargs: conversions.append(args) or asarray(*args, **kwargs)
    )
    assert _encode_prompt_token_ids_b64(result, result.prompt_token_ids) == expected
    assert conversions == []  # the relay sends the cached array as it is
    # Without a request to reuse, the relay converts the response's own ids once.
    assert _encode_prompt_token_ids_b64(SimpleNamespace(), ids) == expected
    assert len(conversions) == 1
    assert "_prompt_token_ids_wire" not in req.__getstate__()


@pytest.mark.parametrize("prompt", ["list", "int32_array", "int64_tensor"])
@pytest.mark.parametrize("read", ["after_the_pickle", "before_the_pickle"])
def test_the_relayed_prompt_is_the_workers_bytes_and_cannot_be_written(read, prompt):
    """The relay sends the bytes the worker got, and no caller can change them.

    A request that relays its prompt keeps the immutable bytes its pickle sends the worker
    (or, when the relay reads it before the pickle, immutable bytes of its own), whether it
    holds the prompt as a list or as the int32 buffer it copies a flat array or tensor into.
    The array a read returns cannot be written or made writable again, and a caller that
    changes its layout, or the layout of any array it views, leaves the next read as it was.
    """
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    ids = _ids()
    prompt_token_ids = {
        "list": ids.tolist(),
        "int32_array": ids,
        "int64_tensor": torch.from_numpy(ids.astype(np.int64)),
    }[prompt]
    req = GenerationRequest(
        prompt_token_ids=prompt_token_ids,
        sampling_params=SamplingParams(max_tokens=1),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
        keep_prompt_int32=True,
    )
    if read == "before_the_pickle":
        relayed = req.prompt_token_ids_int32()
        _, sent = req.__getstate__()["_prompt_token_ids"]  # submitting pickles it once
    else:
        _, sent = req.__getstate__()["_prompt_token_ids"]
        relayed = req.prompt_token_ids_int32()
        # The very bytes the worker got.
        assert np.shares_memory(relayed, np.frombuffer(sent, dtype=np.int32))
    with pytest.raises(ValueError):
        relayed.flags.writeable = True
    with pytest.raises(ValueError):
        relayed[0] = -1
    assert relayed.tobytes() == sent == ids.tobytes()
    # Read the prompt in column order through every array the caller can reach.
    arr = relayed
    while isinstance(arr, np.ndarray):
        with warnings.catch_warnings():
            # Setting an array's shape or strides in place may warn as deprecated.
            warnings.simplefilter("ignore", DeprecationWarning)
            arr.shape = (2, arr.size // 2)
            arr.strides = (arr.itemsize, 2 * arr.itemsize)
        arr = arr.base
    assert relayed.tobytes() != sent  # the caller's own array reads the new order
    assert req.prompt_token_ids_int32().tobytes() == sent  # a later read does not


def test_postprocessed_response_counts_the_prompt_without_building_the_list():
    from tensorrt_llm.executor.postproc_worker import PostprocWorker
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.metrics import MetricNames

    ids = _ids()
    req = GenerationRequest(
        prompt_token_ids=_relay(ids), sampling_params=SamplingParams(max_tokens=1)
    )
    result = GenerationResult(req)
    # The postprocess worker's final record has the cached-token count but no prompt.
    result._handle_response(
        PostprocWorker.Output(
            client_id=1,
            res="mock_sse_data",
            is_final=True,
            metrics={MetricNames.PROMPT_CACHE_CACHED_TOKENS: 256},
            finish_reason="length",
            num_generated_tokens=1,
        )
    )
    assert result.metrics_dict[MetricNames.PROMPT_TOKENS] == len(ids)
    assert req.__dict__["_prompt_token_ids"] is None


@pytest.mark.parametrize("request_type", [None, "context_only"])
def test_a_request_keeps_the_wire_encoding_only_when_asked(request_type):
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    params = DisaggregatedParams(request_type=request_type) if request_type else None
    # Without the caller's ask, not even a context-only request keeps the array its pickle built.
    req = GenerationRequest(
        prompt_token_ids=_ids().tolist(),
        sampling_params=SamplingParams(max_tokens=1),
        disaggregated_params=params,
    )
    req.__getstate__()
    assert "_prompt_token_ids_wire" not in req.__dict__
    assert req.prompt_token_ids_int32().tobytes() == _ids().tobytes()
    req.prompt_token_ids = [6, 7, 8]
    assert "_prompt_token_ids_wire" not in req.__dict__
    np.testing.assert_array_equal(req.prompt_token_ids_int32(), np.array([6, 7, 8], dtype=np.int32))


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
