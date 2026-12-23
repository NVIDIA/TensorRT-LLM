# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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


@pytest.mark.parametrize("keep", [None, True], ids=["omitted", "true"])
def test_the_keep_flag_reaches_the_request_through_both_generate_async_methods(
    keep: bool | None,
) -> None:
    """LLM.generate_async passes the keep flag to the executor, which passes it to the request.

    The real BaseLLM.generate_async runs in front of the real GenerationExecutor.generate_async.
    The executor also runs alone, as its own generate method calls it. When a caller omits the
    flag, no request keeps bytes: both defaults are off.
    """
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.llmapi.llm import BaseLLM, PreprocessedInputs, RequestOutput

    submitted = []
    executor = SimpleNamespace(
        _maybe_initialize_iteration_results=lambda: None,
        is_shutdown=lambda: False,
        submit=lambda request: submitted.append(request) or GenerationResult(request),
    )
    executor.generate_async = lambda *args, **kwargs: GenerationExecutor.generate_async(
        executor, *args, **kwargs
    )
    llm = SimpleNamespace(
        _encode_only=False,
        _executor=executor,
        _prepare_sampling_params=lambda sampling_params: sampling_params,
        _check_arguments=lambda *args, **kwargs: None,
        args=SimpleNamespace(mm_encoder_only=False, return_perf_metrics=False),
        tokenizer=None,
        _post_processor_hook=None,
    )
    llm_kwargs = {} if keep is None else {"_keep_prompt_int32": keep}
    output = BaseLLM.generate_async(
        llm,
        PreprocessedInputs(prompt_token_ids=_ids().tolist()),
        SamplingParams(max_tokens=1),
        **llm_kwargs,
    )
    executor_kwargs = {} if keep is None else {"keep_prompt_int32": keep}
    executor.generate_async(_ids().tolist(), SamplingParams(max_tokens=1), **executor_kwargs)
    assert [("_prompt_token_ids_wire" in req.__dict__) for req in submitted] == [bool(keep)] * 2
    assert isinstance(output, RequestOutput)


def _kept(prompt, **kwargs) -> GenerationRequest:
    """A context-only request that keeps its prompt's int32 bytes, as a relaying route builds it."""
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    return GenerationRequest(
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(max_tokens=1),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
        keep_prompt_int32=True,
        **kwargs,
    )


def _round_trip(req: GenerationRequest) -> GenerationRequest:
    return pickle.loads(pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL))


@pytest.mark.parametrize("prompt", ["list", "int32_array", "empty"])
def test_a_kept_prompt_reaches_the_worker_through_a_real_pickle(prompt: str) -> None:
    """The worker decodes the kept bytes into its int32 buffer, and the bytes stay behind.

    A real pickle round trip, as submitting does: the decoded request holds the prompt as an int32
    buffer equal to it, carries no kept bytes of its own, and gives the relay the same bytes.
    """
    ids = _ids(0) if prompt == "empty" else _ids()
    req = _kept(ids if prompt == "int32_array" else ids.tolist())
    raw = req._prompt_int32_bytes()
    assert raw == ids.tobytes()
    worker = _round_trip(req)
    assert "_prompt_token_ids_wire" not in worker.__dict__
    assert worker.__dict__["_prompt_token_ids"] is None
    buf = worker.__dict__["_prompt_token_ids_i32"]
    assert buf.dtype == np.int32
    np.testing.assert_array_equal(buf, ids)
    assert worker._prompt_int32_bytes() == raw
    assert worker.prompt_token_ids == ids.tolist()
    assert req._prompt_int32_bytes() is raw  # pickling leaves the frontend's bytes as they were


def test_a_prompt_tail_takes_precedence_over_the_kept_bytes() -> None:
    """With the prompt-tail transport on, the worker gets only the tail, and relays nothing.

    The frontend still relays the whole prompt from its kept bytes. The decoded worker object
    records the ids left out, so it has no full prompt to give the relay or the getter.
    """
    ids = _ids()
    req = _kept(ids.tolist())
    req._prompt_tail_tokens = 100
    worker = _round_trip(req)
    assert worker._prompt_trimmed_prefix == len(ids) - 100
    np.testing.assert_array_equal(worker.__dict__["_prompt_token_ids_i32"], ids[-100:])
    assert worker._prompt_int32_bytes() is None
    with pytest.raises(RuntimeError, match="carries only its last prompt ids"):
        worker.prompt_token_ids
    assert req._prompt_int32_bytes() == ids.tobytes()


def test_a_copy_and_its_original_each_drop_only_their_own_kept_bytes() -> None:
    """A new prompt set on a copy, or on the original, drops only that object's bytes.

    The thinking-budget path copies a request and sets a new prompt on one of the two. The other
    keeps relaying, and sending, the bytes of the prompt it still holds.
    """
    ids = _ids()
    req = _kept(ids.tolist())
    raw = req._prompt_int32_bytes()
    first, second = copy.copy(req), copy.copy(req)
    first.prompt_token_ids = [9, 9]
    assert first._prompt_int32_bytes() is None
    assert _round_trip(first).prompt_token_ids == [9, 9]
    assert req._prompt_int32_bytes() is raw and second._prompt_int32_bytes() is raw
    req.prompt_token_ids = [7]
    assert req._prompt_int32_bytes() is None
    assert _round_trip(req).prompt_token_ids == [7]
    assert second._prompt_int32_bytes() is raw
    assert _round_trip(second).prompt_token_ids == ids.tolist()


def test_the_setter_drops_the_kept_bytes_of_an_array_prompt() -> None:
    """A prompt kept from an int32 array is dropped, buffer and bytes, with a new prompt."""
    req = _kept(_ids())
    req.prompt_token_ids = [6, 7, 8]
    assert req.__dict__["_prompt_token_ids_i32"] is None
    assert req._prompt_int32_bytes() is None
    assert _round_trip(req).prompt_token_ids == [6, 7, 8]


@pytest.mark.parametrize("prompt", ["nested_list", "2d_array"])
def test_a_prompt_that_is_not_flat_keeps_no_bytes(prompt: str) -> None:
    """Only a flat prompt has an int32 encoding, so the relay converts any other prompt itself."""
    nested = [[1, 2, 3], [4, 5, 6]]
    req = _kept(nested if prompt == "nested_list" else np.array(nested, dtype=np.int32))
    assert "_prompt_token_ids_wire" not in req.__dict__
    assert req._prompt_int32_bytes() is None
    assert _round_trip(req).prompt_token_ids == nested


def test_no_code_edits_a_prompt_list_in_place() -> None:
    """Prompt writers assign a new list, so a request's int32 buffer and kept bytes never go stale.

    The setter drops both. An edit in place, such as `req.prompt_token_ids.append(...)`, would
    leave the worker and the relay reading the old prompt. This pins that the packages that build
    and send requests make none.
    """
    import ast
    import pathlib

    import tensorrt_llm

    root = pathlib.Path(tensorrt_llm.__file__).parent
    methods = {"append", "extend", "insert", "pop", "remove", "clear", "sort", "reverse"}

    def is_prompt(node: ast.AST) -> bool:
        return isinstance(node, ast.Attribute) and node.attr in (
            "prompt_token_ids",
            "_prompt_token_ids",
        )

    def is_item_of_prompt(node: ast.AST) -> bool:
        return isinstance(node, ast.Subscript) and is_prompt(node.value)

    def edits_in_place(node: ast.AST) -> bool:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            return node.func.attr in methods and is_prompt(node.func.value)
        if isinstance(node, ast.AugAssign):
            return is_prompt(node.target) or is_item_of_prompt(node.target)
        if isinstance(node, (ast.Assign, ast.Delete)):
            return any(is_item_of_prompt(target) for target in node.targets)
        return False

    packages = [root / name for name in ("executor", "inputs", "llmapi", "serve")]
    files = [path for package in packages for path in sorted(package.rglob("*.py"))]
    # A missing package would make the check pass on nothing.
    assert all(package.is_dir() for package in packages) and len(files) > 100, (root, len(files))
    edits = [
        f"{path.relative_to(root)}:{getattr(node, 'lineno', '?')}"
        for path in files
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if edits_in_place(node)
    ]
    assert edits == [], (
        "assign a new list to prompt_token_ids instead of editing it in place: the setter drops "
        f"the request's int32 buffer and kept bytes, which the worker and the relay read: {edits}"
    )
