# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the OpenEngine Generate adapter."""

import asyncio
import base64
import gc
import hashlib
import hmac
import json
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Protocol

import pytest

grpc = pytest.importorskip(  # noqa: E402
    "grpc", reason='gRPC runtime not installed (pip install "grpcio>=1.73.1,<2")'
)
pytest.importorskip("grpc_health", reason="gRPC health runtime not installed")
from servicer_context import AbortError, FakeServicerContext  # noqa: E402

import tensorrt_llm.grpc.openengine.disagg as oe_disagg  # noqa: E402
import tensorrt_llm.grpc.openengine.formatting as oe_formatting  # noqa: E402
import tensorrt_llm.grpc.openengine.servicer as openengine_servicer  # noqa: E402
import tensorrt_llm.grpc.openengine.streaming as oe_streaming  # noqa: E402
from tensorrt_llm.contracts.engine.v1.bindings import common_pb2  # noqa: E402
from tensorrt_llm.executor.base_worker import BaseWorker  # noqa: E402
from tensorrt_llm.executor.request import GenerationRequest  # noqa: E402
from tensorrt_llm.executor.utils import RequestError, RequestRejectedError  # noqa: E402
from tensorrt_llm.executor.worker import GenerationExecutorWorker  # noqa: E402
from tensorrt_llm.grpc.openengine.bindings import (  # noqa: E402
    generation_pb2,
    lifecycle_pb2,
    model_pb2,
    openengine_pb2_grpc,
    server_pb2,
)
from tensorrt_llm.grpc.openengine.control import OpenEngineControlServicer  # noqa: E402
from tensorrt_llm.grpc.openengine.request_mapping import sampling_params_from_request  # noqa: E402
from tensorrt_llm.grpc.openengine.servicer import OpenEngineInferenceServicer  # noqa: E402
from tensorrt_llm.llmapi.engine_client.grpc.errors import (  # noqa: E402
    EngineRequestError,
    EngineValidationError,
)
from tensorrt_llm.sampling_params import SamplingParams  # noqa: E402

# Runs on the CPU stage: the engine is stubbed, so nothing here needs a GPU.
pytestmark = pytest.mark.cpu_only


class _FakeTokenizer:
    def convert_ids_to_tokens(
        self, token_ids: Sequence[int], skip_special_tokens: bool = False
    ) -> list[str]:
        del skip_special_tokens
        return [f"token-{token_id}" for token_id in token_ids]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(f"token-{token_id}" for token_id in token_ids)


class _FakeResultHandle:
    """Stands in for GenerationResult, whose __anext__ returns the handle itself.

    Mirrors two properties of the real contract the servicer depends on:
    ``finished`` is set once every sequence has a finish_reason, and the handle
    exposes the last result's fields, so the error paths that report usage
    against the handle see the same data a real one would.
    """

    def __init__(self, results: list[Any]) -> None:
        self._results = results
        self.aborted = False
        self.finished = False
        self.prompt_token_ids: list[int] = []
        self.outputs: list[Any] = []
        self.cached_tokens = 0
        self.error = None

    async def __aiter__(self) -> AsyncIterator[Any]:
        for result in self._results:
            if not hasattr(result, "finished"):
                outputs = getattr(result, "outputs", ()) or ()
                result.finished = bool(outputs) and all(o.finish_reason for o in outputs)
            self.finished = result.finished
            self.prompt_token_ids = getattr(result, "prompt_token_ids", []) or []
            self.outputs = getattr(result, "outputs", []) or []
            self.cached_tokens = getattr(result, "cached_tokens", 0)
            self.error = getattr(result, "error", None)
            yield result

    def abort(self) -> None:
        self.aborted = True


def _fake_llm_args(**overrides: Any) -> SimpleNamespace:
    """The LLM.args fields the servicer reads, with engine-like defaults."""
    args = SimpleNamespace(guided_decoding_backend=None)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


if TYPE_CHECKING:

    class _GetStats(Protocol):
        def __call__(self, timeout: float) -> list[dict[str, int]]: ...


class _FakeLlm:
    _executor: SimpleNamespace
    _collective_rpc: Callable[[str, tuple], list]
    input_processor: SimpleNamespace
    llm_id: str
    check_health: Callable[[], bool]
    get_stats: "_GetStats"

    def __init__(self, results: list[Any]) -> None:
        self.args = _fake_llm_args()
        self.tokenizer = _FakeTokenizer()
        self.result_handle = _FakeResultHandle(results)
        self.generate_kwargs = None
        self.engine_dead = False

    def generate_async(self, **kwargs: Any) -> _FakeResultHandle:
        self.generate_kwargs = kwargs
        kwargs["sampling_params"]._validate()
        if kwargs["sampling_params"].stop == ["AB"]:
            kwargs["sampling_params"]._stop_word_ids = [[10, 11]]
        return self.result_handle


def _logprob(value: float, rank: int) -> SimpleNamespace:
    return SimpleNamespace(logprob=value, rank=rank)


def test_sampling_params_from_request_preserves_portable_options() -> None:
    """OpenEngine optional scalars and stop conditions retain their semantics."""
    request = generation_pb2.GenerateRequest(
        sampling=generation_pb2.SamplingParams(
            temperature=0.0,
            top_p=0.9,
            top_k=20,
            min_p=0.1,
            frequency_penalty=0.2,
            presence_penalty=0.3,
            repetition_penalty=1.1,
            seed=42,
            num_sequences=1,
        ),
        stopping=generation_pb2.StoppingOptions(
            max_tokens=64,
            min_tokens=4,
            conditions=[
                generation_pb2.StopCondition(stop_text="done"),
                generation_pb2.StopCondition(stop_token_id=7),
            ],
            ignore_eos=False,
            include_stop_in_output=True,
        ),
        response=generation_pb2.ResponseOptions(
            return_prompt_logprobs=True,
            prompt_candidates=generation_pb2.CandidateTokenSelection(top_n=3),
            return_output_logprobs=True,
            output_candidates=generation_pb2.CandidateTokenSelection(top_n=4),
        ),
        guided=generation_pb2.GuidedDecoding(regex="[a-z]+"),
    )

    params = sampling_params_from_request(request, "xgrammar")

    assert params.temperature == 0.0
    assert params.top_p == pytest.approx(0.9)
    assert params.top_k == 20
    assert params.min_p == pytest.approx(0.1)
    assert params.frequency_penalty == pytest.approx(0.2)
    assert params.presence_penalty == pytest.approx(0.3)
    assert params.repetition_penalty == pytest.approx(1.1)
    assert params.seed == 42
    assert params.n == 1
    assert params.max_tokens == 64
    assert params.min_tokens == 4
    assert params.stop == ["done"]
    assert params.stop_token_ids == [7]
    assert params.ignore_eos is False
    assert params.include_stop_str_in_output is True
    assert params.prompt_logprobs == 3
    assert params.logprobs == 4
    assert params.guided_decoding.regex == "[a-z]+"


def test_sampling_params_default_truncation_matches_openai() -> None:
    """Unspecified top_p/top_k default to the /v1/completions values (1.0 / 0).

    This keeps a sampling request behaving identically across the HTTP and
    OpenEngine transports.
    """
    request = generation_pb2.GenerateRequest(
        sampling=generation_pb2.SamplingParams(temperature=0.7),
    )

    params = sampling_params_from_request(request)

    assert params.temperature == pytest.approx(0.7)
    assert params.top_p == pytest.approx(1.0)
    assert params.top_k == 0


def test_omitted_max_tokens_is_unbounded_like_openai() -> None:
    """An omitted stopping.max_tokens means "unbounded", not SamplingParams' 32.

    /v1/completions models an absent max_tokens as None and the engine deduces
    the budget from max_seq_len. Inheriting the dataclass default instead would
    silently truncate every OpenEngine request at 32 tokens.
    """
    assert sampling_params_from_request(generation_pb2.GenerateRequest()).max_tokens is None

    with_stopping = generation_pb2.GenerateRequest(
        stopping=generation_pb2.StoppingOptions(min_tokens=1),
    )
    assert sampling_params_from_request(with_stopping).max_tokens is None

    explicit = generation_pb2.GenerateRequest(
        stopping=generation_pb2.StoppingOptions(max_tokens=7),
    )
    assert sampling_params_from_request(explicit).max_tokens == 7


def test_greedy_decoding_with_multiple_sequences_is_rejected() -> None:
    """n/best_of go through SamplingParams._validate(), as on /v1/completions.

    _validate runs only from __post_init__, so assigning n after construction
    would skip the guard that rejects multiple returns under greedy decoding and
    hand the client duplicate sequences reported as distinct samples.
    """
    request = generation_pb2.GenerateRequest(
        sampling=generation_pb2.SamplingParams(temperature=0.0, num_sequences=3),
    )

    with pytest.raises(ValueError, match="[Gg]reedy"):
        sampling_params_from_request(request)


def test_multiple_sequences_are_accepted_when_sampling() -> None:
    """The guard is specific to greedy decoding; n > 1 still works otherwise."""
    request = generation_pb2.GenerateRequest(
        sampling=generation_pb2.SamplingParams(temperature=0.8, num_sequences=3),
    )

    params = sampling_params_from_request(request)

    assert params.n == 3
    assert params.best_of == 3


def test_sampling_params_default_truncation_without_sampling_message() -> None:
    """The truncation defaults are applied even with no sampling message."""
    params = sampling_params_from_request(generation_pb2.GenerateRequest())

    assert params.top_p == pytest.approx(1.0)
    assert params.top_k == 0


def test_sampling_params_explicit_truncation_is_preserved() -> None:
    """Client-provided top_p/top_k are not overridden by the defaults."""
    request = generation_pb2.GenerateRequest(
        sampling=generation_pb2.SamplingParams(temperature=0.7, top_p=0.5, top_k=10),
    )

    params = sampling_params_from_request(request)

    assert params.top_p == pytest.approx(0.5)
    assert params.top_k == 10


def test_token_holdback_from_stop_word_ids() -> None:
    """Holdback withholds (longest stop-word length - 1) trailing tokens."""
    params = SamplingParams(include_stop_str_in_output=False)
    params._stop_word_ids = [[10, 11], [12]]
    assert oe_formatting._token_holdback(params) == 1


def test_token_holdback_zero_when_including_stop() -> None:
    """No holdback is needed when the stop string is kept in the output."""
    params = SamplingParams(include_stop_str_in_output=True)
    params._stop_word_ids = [[10, 11]]
    assert oe_formatting._token_holdback(params) == 0


def test_token_holdback_zero_without_stop_words() -> None:
    """Missing/empty _stop_word_ids degrades to no holdback rather than failing."""
    params = SamplingParams(include_stop_str_in_output=False)
    assert oe_formatting._token_holdback(params) == 0


def test_disaggregated_params_none_for_normal_request() -> None:
    """A request with no phase marker and no kv.session is aggregated (None)."""
    assert oe_disagg.disaggregated_params_from_request(generation_pb2.GenerateRequest()) is None


def test_disaggregated_params_context_only_from_extra() -> None:
    """extra.request_type selects the disaggregation phase."""
    request = generation_pb2.GenerateRequest()
    request.extra.update({"request_type": "context_only"})
    params = oe_disagg.disaggregated_params_from_request(request)
    assert params is not None
    assert params.request_type == "context_only"


def test_independent_prefill_handoffs_keep_distinct_transfer_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.disaggregated_params import MIN_GLOBAL_ID

    nonces = iter((0, (1 << 63) - MIN_GLOBAL_ID - 1))

    def next_nonce(upper: int) -> int:
        assert upper == (1 << 63) - MIN_GLOBAL_ID
        return next(nonces)

    monkeypatch.setattr("secrets.randbelow", next_nonce)
    transfer_ids = []
    for worker in range(2):
        request = generation_pb2.GenerateRequest()
        request.extra.update({"request_type": "context_only"})
        params = oe_disagg.disaggregated_params_from_request(request)
        assert params is not None
        # Independent prefill engines can return the same local context ID.
        params.ctx_request_id = 274
        params.ctx_info_endpoint = f"tcp://127.0.0.1:{7001 + worker}"
        response = oe_disagg.prefill_ready_response("req", params, "NIXL")
        handoff = generation_pb2.GenerateResponse.FromString(response.SerializeToString())
        follow_up = generation_pb2.GenerateRequest()
        follow_up.kv.session.CopyFrom(handoff.prefill_ready.kv_session)
        decoded = oe_disagg.disaggregated_params_from_request(follow_up)
        assert decoded is not None
        assert decoded.ctx_request_id == 274
        transfer_ids.append(decoded.disagg_request_id)

    assert transfer_ids == [MIN_GLOBAL_ID, (1 << 63) - 1]


def test_disaggregated_params_invalid_request_type() -> None:
    request = generation_pb2.GenerateRequest()
    request.extra.update({"request_type": "bogus"})
    with pytest.raises(ValueError):
        oe_disagg.disaggregated_params_from_request(request)


def test_disaggregated_params_generation_only_from_session() -> None:
    """A kv.session handle decodes back into generation_only ctx params."""
    request = generation_pb2.GenerateRequest()
    session = request.kv.session
    session.session_id = "42"
    session.dp_rank = 1
    session.endpoints.add(host="10.0.0.5", port=9100, protocol="UCX")
    session.attributes_struct.update(
        {
            "opaque_state": base64.b64encode(b"kvstate").decode(),
            "first_gen_tokens": [7, 8],
        }
    )

    params = oe_disagg.disaggregated_params_from_request(request)

    assert params.request_type == "generation_only"
    assert params.ctx_request_id == 42
    assert params.ctx_dp_rank == 1
    assert params.ctx_info_endpoint == "10.0.0.5:9100"
    assert params.opaque_state == b"kvstate"
    assert params.first_gen_tokens == [7, 8]


def test_disaggregated_params_session_id_must_be_int() -> None:
    request = generation_pb2.GenerateRequest()
    request.kv.session.session_id = "not-an-int"
    with pytest.raises(ValueError):
        oe_disagg.disaggregated_params_from_request(request)


def test_prefill_ready_round_trip() -> None:
    """A context handoff packs into PrefillReady and decodes back identically."""
    params = oe_disagg.DisaggregatedParams(
        request_type="context_only",
        ctx_request_id=99,
        ctx_dp_rank=2,
        ctx_info_endpoint="1.2.3.4:5555",
        opaque_state=b"state-bytes",
        first_gen_tokens=[11, 12],
    )

    resp = oe_disagg.prefill_ready_response("req-1", params, transfer_backend="NIXL")

    assert resp.WhichOneof("event") == "prefill_ready"
    session = resp.prefill_ready.kv_session
    assert session.session_id == "99"
    assert session.dp_rank == 2
    assert session.transfer_backend == "NIXL"
    assert session.endpoints[0].host == "1.2.3.4"
    assert session.endpoints[0].port == 5555

    follow_up = generation_pb2.GenerateRequest()
    follow_up.kv.session.CopyFrom(session)
    decoded = oe_disagg.disaggregated_params_from_request(follow_up)
    assert decoded.request_type == "generation_only"
    assert decoded.ctx_request_id == 99
    assert decoded.ctx_dp_rank == 2
    assert decoded.opaque_state == b"state-bytes"
    assert decoded.first_gen_tokens == [11, 12]


def test_prefill_ready_round_trip_full_handoff() -> None:
    """The full disagg handoff (draft tokens, ids, schedule style, usage, dp_rank=0) round-trips."""
    from tensorrt_llm.disaggregated_params import DisaggScheduleStyle

    params = oe_disagg.DisaggregatedParams(
        request_type="context_only",
        ctx_request_id=7,
        ctx_dp_rank=0,  # explicit 0 must not collapse to "unset"
        opaque_state=b"s",
        first_gen_tokens=[1],
        draft_tokens=[2, 3, 4],
        disagg_request_id=123456789012345,
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        ctx_usage={"prompt_tokens": 5, "total_tokens": 6},
    )

    resp = oe_disagg.prefill_ready_response("r", params, transfer_backend="")
    follow_up = generation_pb2.GenerateRequest()
    follow_up.kv.session.CopyFrom(resp.prefill_ready.kv_session)
    decoded = oe_disagg.disaggregated_params_from_request(follow_up)

    assert decoded.draft_tokens == [2, 3, 4]
    assert decoded.disagg_request_id == 123456789012345
    assert decoded.ctx_dp_rank == 0
    assert decoded.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
    assert decoded.ctx_usage == {"prompt_tokens": 5, "total_tokens": 6}


def test_disaggregated_params_dp_rank_none_preserved() -> None:
    """An unset ctx_dp_rank round-trips as None, not 0."""
    params = oe_disagg.DisaggregatedParams(
        request_type="context_only", ctx_request_id=1, opaque_state=b"x"
    )
    resp = oe_disagg.prefill_ready_response("r", params, transfer_backend="")
    follow_up = generation_pb2.GenerateRequest()
    follow_up.kv.session.CopyFrom(resp.prefill_ready.kv_session)
    decoded = oe_disagg.disaggregated_params_from_request(follow_up)
    assert decoded.ctx_dp_rank is None


def test_prefill_ready_carries_first_gen_log_probs() -> None:
    """Verbose logprobs (dict[int, Logprob] per position) survive the handoff."""
    from tensorrt_llm.llmapi.engine_client.result import Logprob

    params = oe_disagg.DisaggregatedParams(
        request_type="context_only",
        ctx_request_id=1,
        opaque_state=b"x",
        first_gen_log_probs=[
            {3681: Logprob(logprob=-0.68, rank=1), 5982: Logprob(logprob=-1.8, rank=2)},
        ],
    )
    resp = oe_disagg.prefill_ready_response("r", params, transfer_backend="")
    follow_up = generation_pb2.GenerateRequest()
    follow_up.kv.session.CopyFrom(resp.prefill_ready.kv_session)
    decoded = oe_disagg.disaggregated_params_from_request(follow_up)

    fglp = decoded.first_gen_log_probs
    assert isinstance(fglp, list) and len(fglp) == 1
    entry = fglp[0]
    assert set(entry) == {3681, 5982}
    assert entry[3681].logprob == pytest.approx(-0.68)
    assert entry[3681].rank == 1
    assert entry[5982].rank == 2


def test_first_gen_log_probs_simple_format_round_trip() -> None:
    """Simple logprobs (per-token float) survive the serialize/deserialize."""
    serialized = oe_disagg._serialize_first_gen_log_probs([-0.1, -0.2])
    restored = oe_disagg._deserialize_first_gen_log_probs(serialized)
    assert restored == [pytest.approx(-0.1), pytest.approx(-0.2)]


def test_sampling_params_records_only_provided_fields() -> None:
    """Only client-supplied sampling fields are recorded, not the materialized defaults."""
    request = generation_pb2.GenerateRequest(sampling=generation_pb2.SamplingParams(top_p=0.8))
    params = sampling_params_from_request(request)
    provided = params._request_provided_fields
    assert provided is not None
    assert "top_p" in provided
    # temperature/top_k were materialized as defaults, not client-provided.
    assert "temperature" not in provided
    assert "top_k" not in provided


def test_generate_streams_incremental_events_and_final_usage() -> None:
    """Generate emits non-cumulative deltas and one terminal event with usage."""
    prompt_logprobs = [
        {2: _logprob(-0.2, 1), 3: _logprob(-1.2, 2)},
        {10: _logprob(-0.3, 1), 12: _logprob(-1.3, 2)},
    ]
    first_output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[
            {
                10: _logprob(-2.3, 3),
                12: _logprob(-0.3, 1),
                14: _logprob(-1.3, 2),
            }
        ],
        prompt_logprobs=prompt_logprobs,
        finish_reason=None,
        stop_reason=None,
    )
    final_output = SimpleNamespace(
        index=0,
        token_ids=[10, 11],
        text="AB",
        logprobs=[
            {
                10: _logprob(-2.3, 3),
                12: _logprob(-0.3, 1),
                14: _logprob(-1.3, 2),
            },
            {11: _logprob(-0.4, 1), 13: _logprob(-1.4, 2)},
        ],
        prompt_logprobs=prompt_logprobs,
        finish_reason="length",
        stop_reason=None,
    )
    results = [
        SimpleNamespace(
            prompt_token_ids=[1, 2], outputs=[first_output], cached_tokens=1, error=None
        ),
        SimpleNamespace(
            prompt_token_ids=[1, 2], outputs=[final_output], cached_tokens=1, error=None
        ),
    ]
    llm = _FakeLlm(results)
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    context = FakeServicerContext(
        metadata=(
            ("traceparent", "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"),
            ("tracestate", "vendor=value"),
        )
    )
    request = generation_pb2.GenerateRequest(
        request_id="request-1",
        model="test-model",
        prompt="hello",
        sampling=generation_pb2.SamplingParams(temperature=0.7),
        stopping=generation_pb2.StoppingOptions(max_tokens=2),
        response=generation_pb2.ResponseOptions(
            return_prompt_logprobs=True,
            prompt_candidates=generation_pb2.CandidateTokenSelection(top_n=2),
            return_output_logprobs=True,
            output_candidates=generation_pb2.CandidateTokenSelection(top_n=2),
        ),
        kv=generation_pb2.KvOptions(cache_salt="tenant-a"),
    )

    async def collect_responses() -> list[generation_pb2.GenerateResponse]:
        return [response async for response in servicer.Generate(request, context)]

    responses = asyncio.run(collect_responses())

    assert [response.WhichOneof("event") for response in responses] == [
        "prompt",
        "token",
        "token",
        "finished",
    ]
    assert [token.token_id for token in responses[1].token.tokens] == [10]
    assert responses[1].token.text == "A"
    assert responses[1].token.tokens[0].rank == 3
    assert [candidate.token_id for candidate in responses[1].token.tokens[0].candidates] == [
        12,
        14,
    ]
    assert [token.token_id for token in responses[2].token.tokens] == [11]
    assert responses[2].token.text == "B"
    assert responses[3].finished.output_index == 0
    assert responses[3].finished.reason == generation_pb2.FINISH_REASON_LENGTH
    assert responses[3].usage.prompt_tokens == 2
    assert responses[3].usage.completion_tokens == 2
    assert responses[3].usage.total_tokens == 4
    assert responses[3].usage.cached_prompt_tokens == 1
    assert not responses[0].prompt.tokens[0].HasField("logprob")
    assert responses[0].prompt.tokens[1].logprob == pytest.approx(-0.2)
    assert [candidate.token_id for candidate in responses[0].prompt.tokens[1].candidates] == [
        2,
        3,
    ]

    assert llm.generate_kwargs["inputs"] == "hello"
    assert llm.generate_kwargs["streaming"] is True
    assert llm.generate_kwargs["cache_salt"] == "tenant-a"
    assert llm.generate_kwargs["trace_headers"] == {
        "traceparent": "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01",
        "tracestate": "vendor=value",
    }
    assert llm.generate_kwargs["sampling_params"].temperature == pytest.approx(0.7)
    assert llm.generate_kwargs["sampling_params"].max_tokens == 2


def test_generate_sets_usage_only_on_last_simultaneous_finish() -> None:
    """Simultaneous n>1 completions attach cumulative usage only to the final event."""
    outputs = [
        SimpleNamespace(
            index=index,
            token_ids=[10 + index],
            text=str(index),
            logprobs=[],
            prompt_logprobs=[],
            finish_reason="length",
            stop_reason=None,
        )
        for index in range(2)
    ]
    result = SimpleNamespace(prompt_token_ids=[1], outputs=outputs, cached_tokens=0, error=None)
    llm = _FakeLlm([result])
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    request = generation_pb2.GenerateRequest(
        request_id="request-2",
        model="test-model",
        token_ids=generation_pb2.TokenIds(ids=[1]),
        sampling=generation_pb2.SamplingParams(num_sequences=2),
    )

    async def collect_responses() -> list[generation_pb2.GenerateResponse]:
        return [response async for response in servicer.Generate(request, FakeServicerContext())]

    responses = asyncio.run(collect_responses())
    finished = [response for response in responses if response.HasField("finished")]

    assert [response.finished.output_index for response in finished] == [0, 1]
    assert not finished[0].HasField("usage")
    assert finished[1].HasField("usage")
    assert finished[1].usage.completion_tokens == 2


def test_generate_does_not_stream_excluded_stop_prefix() -> None:
    """A partial multi-token stop is withheld until the terminal update removes it."""
    partial_stop = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        prompt_logprobs=[],
        finish_reason=None,
        stop_reason=None,
    )
    stopped = SimpleNamespace(
        index=0,
        token_ids=[],
        text="",
        logprobs=[],
        prompt_logprobs=[],
        finish_reason="stop",
        stop_reason="AB",
    )
    results = [
        SimpleNamespace(prompt_token_ids=[1], outputs=[partial_stop], cached_tokens=0, error=None),
        SimpleNamespace(prompt_token_ids=[1], outputs=[stopped], cached_tokens=0, error=None),
    ]
    servicer = OpenEngineInferenceServicer(_FakeLlm(results), model="test-model")
    request = generation_pb2.GenerateRequest(
        request_id="request-3",
        model="test-model",
        prompt="hello",
        stopping=generation_pb2.StoppingOptions(
            conditions=[generation_pb2.StopCondition(stop_text="AB")]
        ),
    )

    async def collect_responses() -> list[generation_pb2.GenerateResponse]:
        return [response async for response in servicer.Generate(request, FakeServicerContext())]

    responses = asyncio.run(collect_responses())

    assert [response.WhichOneof("event") for response in responses] == ["finished"]
    assert responses[0].finished.stop_match.stop_text == "AB"


def test_generate_aborts_when_response_stream_closes() -> None:
    """Closing an accepted response stream aborts unfinished engine work."""
    output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        prompt_logprobs=[],
        finish_reason=None,
        stop_reason=None,
    )
    result = SimpleNamespace(prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None)
    llm = _FakeLlm([result])
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    request = generation_pb2.GenerateRequest(
        request_id="request-4",
        model="test-model",
        prompt="hello",
    )

    async def close_after_first_response() -> None:
        responses = servicer.Generate(request, FakeServicerContext())
        response = await responses.__anext__()
        assert response.HasField("token")
        assert isinstance(responses, AsyncGenerator)
        await responses.aclose()

    asyncio.run(close_after_first_response())

    assert llm.result_handle.aborted


def test_generate_releases_result_after_completion() -> None:
    """A finished stream releases its result while its consumer task is still alive."""

    class _SelfIteratingHandle(_FakeResultHandle):
        """Iterates the way GenerationResult does: ``__aiter__`` returns the handle."""

        def __aiter__(self) -> "_SelfIteratingHandle":
            self._iterator = iter(self._results)
            return self

        async def __anext__(self) -> Any:
            try:
                result = next(self._iterator)
            except StopIteration:
                raise StopAsyncIteration from None
            result.finished = all(o.finish_reason for o in result.outputs)
            self.finished = result.finished
            self.prompt_token_ids = result.prompt_token_ids
            self.outputs = result.outputs
            self.cached_tokens = result.cached_tokens
            self.error = result.error
            return result

    output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        prompt_logprobs=[],
        finish_reason="length",
        stop_reason=None,
    )
    result = SimpleNamespace(prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None)
    handle_refs = []

    class _HandOffLlm:
        """Gives each result handle to the servicer and keeps only a weak reference."""

        args = _fake_llm_args()
        tokenizer = _FakeTokenizer()

        def generate_async(self, **kwargs: Any) -> _SelfIteratingHandle:
            kwargs["sampling_params"]._validate()
            handle = _SelfIteratingHandle([result])
            handle_refs.append(weakref.ref(handle))
            return handle

    servicer = OpenEngineInferenceServicer(_HandOffLlm(), model="test-model")
    request = generation_pb2.GenerateRequest(
        request_id="request-release",
        model="test-model",
        prompt="hello",
    )
    context = FakeServicerContext()

    async def consume() -> None:
        async for _ in servicer.Generate(request, context):
            pass
        assert len(handle_refs) == 1
        assert handle_refs[0]() is None

    asyncio.run(consume())


@pytest.mark.threadleak(enabled=False)
def test_generate_releases_rpc_contexts_without_gc() -> None:
    """Completed real gRPC contexts must not accumulate when cyclic GC is disabled."""
    context_types: dict[int, type] = {}
    output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        prompt_logprobs=[],
        finish_reason="length",
        stop_reason=None,
    )
    result = SimpleNamespace(prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None)

    class _TrackingServicer(OpenEngineInferenceServicer):
        async def Generate(
            self, request: generation_pb2.GenerateRequest, context: grpc.aio.ServicerContext
        ) -> AsyncIterator[generation_pb2.GenerateResponse]:
            context_types[id(context)] = type(context)
            async for response in super().Generate(request, context):
                yield response

    async def exercise_server() -> None:
        servicer = _TrackingServicer(_FakeLlm([result]), model="test-model")
        server = grpc.aio.server()
        openengine_pb2_grpc.add_InferenceServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                stub = openengine_pb2_grpc.InferenceStub(channel)
                for i in range(100):
                    request = generation_pb2.GenerateRequest(
                        request_id=f"release-{i}", model="test-model", prompt="hello"
                    )
                    responses = [response async for response in stub.Generate(request, timeout=5)]
                    assert responses[-1].HasField("finished")
                assert servicer.active_request_count() == 0
                # Let gRPC finish its transport cleanup while the server remains
                # live. No collection is allowed to rescue a context cycle.
                deadline = asyncio.get_running_loop().time() + 5
                while True:
                    await asyncio.sleep(0.01)
                    retained = sum(
                        context_types.get(id(obj)) is type(obj) for obj in gc.get_objects()
                    )
                    if retained == 0 or asyncio.get_running_loop().time() >= deadline:
                        break
                assert retained == 0, f"Retained {retained} completed RPC contexts without GC"
        finally:
            await server.stop(0)

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        asyncio.run(exercise_server())
    finally:
        if gc_was_enabled:
            gc.enable()


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("cancel_point", ["engine", "write"])
def test_generate_aborts_on_transport_cancellation(cancel_point: str) -> None:
    """Cancellation aborts work during an engine wait or a suspended response yield."""

    async def exercise_server() -> None:
        entered = asyncio.Event()
        aborted = asyncio.Event()
        streams = []

        class _BlockingHandle(_FakeResultHandle):
            async def __aiter__(self) -> AsyncIterator[SimpleNamespace]:
                if cancel_point == "engine":
                    entered.set()
                    await asyncio.Event().wait()
                yield SimpleNamespace(
                    prompt_token_ids=[1],
                    outputs=[
                        SimpleNamespace(
                            index=0,
                            token_ids=[10],
                            text="A",
                            logprobs=[],
                            prompt_logprobs=[],
                            finish_reason=None,
                            stop_reason=None,
                        )
                    ],
                    cached_tokens=0,
                    error=None,
                    finished=False,
                )

            def abort(self) -> None:
                super().abort()
                aborted.set()

        llm = _FakeLlm([])
        llm.result_handle = _BlockingHandle([])
        servicer = OpenEngineInferenceServicer(llm, model="test-model")

        async def generate(
            request: generation_pb2.GenerateRequest, context: grpc.aio.ServicerContext
        ) -> None:
            stream = servicer.Generate(request, context)
            # Keep the generator alive so finalization cannot mask a missing
            # task callback when cancellation happens outside __anext__.
            streams.append(stream)
            async for _ in stream:
                entered.set()
                await asyncio.Event().wait()  # A transport write under backpressure.

        server = grpc.aio.server()
        server.add_generic_rpc_handlers(
            (
                grpc.method_handlers_generic_handler(
                    "test.Inference",
                    {
                        "Generate": grpc.unary_stream_rpc_method_handler(
                            generate, request_deserializer=generation_pb2.GenerateRequest.FromString
                        )
                    },
                ),
            )
        )
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                generate_rpc = channel.unary_stream(
                    "/test.Inference/Generate",
                    request_serializer=generation_pb2.GenerateRequest.SerializeToString,
                )
                request = generation_pb2.GenerateRequest(
                    request_id="cancel", model="test-model", prompt="hello"
                )
                call = generate_rpc(request, timeout=10)
                await asyncio.wait_for(entered.wait(), timeout=5)
                assert call.cancel()
                await asyncio.wait_for(aborted.wait(), timeout=5)
                assert llm.result_handle.aborted
        finally:
            await server.stop(0)
            for stream in streams:
                assert isinstance(stream, AsyncGenerator)
                await stream.aclose()
        assert servicer.active_request_count() == 0

    asyncio.run(exercise_server())


def test_generate_aborts_stalled_response_consumer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stalled response consumer cannot leave engine output buffering indefinitely."""
    output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        prompt_logprobs=[],
        finish_reason=None,
        stop_reason=None,
    )
    result = SimpleNamespace(prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None)
    llm = _FakeLlm([result])
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    request = generation_pb2.GenerateRequest(
        request_id="request-5",
        model="test-model",
        prompt="hello",
    )
    monkeypatch.setattr(openengine_servicer, "RESPONSE_STALL_TIMEOUT_SECONDS", 0.0)

    async def stall_after_first_response() -> generation_pb2.GenerateResponse:
        responses = servicer.Generate(request, FakeServicerContext())
        first_response = await responses.__anext__()
        assert first_response.HasField("token")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        stalled_response = await responses.__anext__()
        assert isinstance(responses, AsyncGenerator)
        await responses.aclose()
        return stalled_response

    response = asyncio.run(stall_after_first_response())

    assert llm.result_handle.aborted
    assert response.error.code == openengine_servicer.error_pb2.ERROR_CODE_OVERLOADED
    assert response.error.retryable


def test_generate_does_not_abort_slow_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow engine (long gap before output) is not misread as a stalled consumer."""
    output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        prompt_logprobs=[],
        finish_reason="stop",
        stop_reason=None,
    )
    result = SimpleNamespace(
        prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None, finished=True
    )

    class _SlowEngineHandle:
        def __init__(self) -> None:
            self.aborted = False

        async def __aiter__(self):
            # No output for longer than the stall timeout; nothing is pending
            # delivery, so a correct watchdog must not fire.
            await asyncio.sleep(0.05)
            yield result

        def abort(self) -> None:
            self.aborted = True

    handle = _SlowEngineHandle()

    def _generate_async(**kwargs):
        kwargs["sampling_params"]._validate()
        return handle

    llm = SimpleNamespace(
        args=_fake_llm_args(),
        tokenizer=_FakeTokenizer(),
        result_handle=handle,
        generate_async=_generate_async,
    )
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    request = generation_pb2.GenerateRequest(
        request_id="slow-1", model="test-model", prompt="hello"
    )
    monkeypatch.setattr(openengine_servicer, "RESPONSE_STALL_TIMEOUT_SECONDS", 0.02)

    async def collect() -> list:
        return [r async for r in servicer.Generate(request, FakeServicerContext())]

    responses = asyncio.run(collect())

    assert not handle.aborted
    assert [r.WhichOneof("event") for r in responses] == ["token", "finished"]


@pytest.mark.parametrize(
    "value",
    [
        "7",
        "not-an-integer",
    ],
)
def test_generate_rejects_unsupported_priority_metadata(value: str) -> None:
    servicer = OpenEngineInferenceServicer(_FakeLlm([]), model="test-model")
    context = FakeServicerContext(metadata=(("openengine-priority", value),))
    request = generation_pb2.GenerateRequest(
        request_id="request-6",
        model="test-model",
        prompt="hello",
    )

    async def collect_responses() -> None:
        async for _ in servicer.Generate(request, context):
            pass

    with pytest.raises(AbortError):
        asyncio.run(collect_responses())

    assert context.abort_code == grpc.StatusCode.UNIMPLEMENTED


@pytest.mark.parametrize("enable_attention_dp, rank", [(True, 2), (False, 0)])
def test_generate_maps_target_dp_rank_to_strict_scheduling(
    enable_attention_dp: bool, rank: int
) -> None:
    """A Dynamo route must not be relaxed onto a rank that lacks the selected prefix."""
    llm = _FakeLlm([])
    llm.args.enable_attention_dp = enable_attention_dp
    llm.args.tensor_parallel_size = 4
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    context = FakeServicerContext(metadata=(("openengine-target-dp-rank", str(rank)),))
    request = generation_pb2.GenerateRequest(
        request_id="request-dp-rank",
        model="test-model",
        prompt="hello",
    )

    async def collect_responses() -> None:
        async for _ in servicer.Generate(request, context):
            pass

    asyncio.run(collect_responses())

    scheduling_params = llm.generate_kwargs["scheduling_params"]
    assert scheduling_params.attention_dp_rank == rank
    assert scheduling_params.attention_dp_relax is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size,targeting,rank,status,detail",
    [
        (4, True, 1, None, ""),
        (4, True, 4, grpc.StatusCode.INVALID_ARGUMENT, "[0, 4)"),
        (4, False, 0, grpc.StatusCode.UNIMPLEMENTED, "not supported by this engine"),
        (None, True, 1, grpc.StatusCode.UNIMPLEMENTED, "attention_dp_size"),
        (1, False, 0, None, ""),
        (1, False, 1, grpc.StatusCode.UNIMPLEMENTED, "not supported by this engine"),
    ],
)
async def test_remote_discovered_dp_rank_reaches_engine_request(
    size: int | None, targeting: bool, rank: int, status: grpc.StatusCode | None, detail: str
) -> None:
    from tensorrt_llm.contracts.engine.v1 import bindings as engine_pb
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
    from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import RequestMapper

    cache = CapabilityCache()
    llm = _FakeLlm([])
    llm._executor = SimpleNamespace(is_external_grpc_engine=True, capabilities=cache)
    # Local affinity must not force a conversation ID on remote rank hints.
    llm.args.enable_attention_dp = True
    llm.args.attention_dp_config = SimpleNamespace(kv_cache_routing_conversation_affinity=True)
    inference = OpenEngineInferenceServicer(
        llm, model="test-model", subagent_affinity_auth_key="key"
    )
    control = OpenEngineControlServicer(llm, "test-model", inference)

    initial = await control.GetServerInfo(server_pb2.GetServerInfoRequest(), FakeServicerContext())
    assert not initial.parallelism.HasField("data_parallel_size")
    caps = engine_pb.capabilities_pb2.Capabilities()
    caps.sched.dp_targeting = targeting
    if size is not None:
        caps.parallel.attention_dp_enabled = True
        caps.parallel.attention_dp_size = size
    cache.update(caps)
    info = await control.GetServerInfo(server_pb2.GetServerInfoRequest(), FakeServicerContext())
    assert info.parallelism.HasField("data_parallel_size") is (size is not None)
    if size is not None:
        assert info.parallelism.data_parallel_size == (size if targeting else 1)
    assert info.extra["trtllm_supports_dp_rank_targeting"] is (targeting and size is not None)
    assert info.extra["trtllm_supports_subagent_affinity"] is False

    context = FakeServicerContext(metadata=(("openengine-target-dp-rank", str(rank)),))
    request = generation_pb2.GenerateRequest(
        request_id="remote-dp", model="test-model", prompt="hi"
    )
    request.extra.update({"request_type": "context_and_generation"})
    if status is not None:
        with pytest.raises(AbortError) as error:
            async for _ in inference.Generate(request, context):
                pass
        assert error.value.code == status
        assert error.value.details and detail in error.value.details
        assert llm.generate_kwargs is None
        return

    async for _ in inference.Generate(request, context):
        pass
    assert llm.generate_kwargs is not None
    assert llm.generate_kwargs["disaggregated_params"] is None
    mapped = (
        RequestMapper(cache, tokenizer=llm.tokenizer)
        .prepare_request(
            handle=1,
            prompt_token_ids=[1, 2, 3],
            sampling_params=SimpleNamespace(max_tokens=4, end_id=2),
            scheduling_params=llm.generate_kwargs["scheduling_params"],
        )
        .request
    )
    if targeting:
        assert mapped.sched.attention_dp_rank == rank
        assert mapped.sched.HasField("attention_dp_relax")
        assert mapped.sched.attention_dp_relax is False
    else:
        assert not mapped.HasField("sched")


@pytest.mark.asyncio
async def test_remote_guides_follow_engine_updates() -> None:
    from tensorrt_llm.contracts.engine.v1.bindings import capabilities_pb2 as pb
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache

    cache = CapabilityCache()
    llm = _FakeLlm([])
    llm.args.reasoning_parser = None
    llm._executor = SimpleNamespace(is_external_grpc_engine=True, capabilities=cache)
    inference = OpenEngineInferenceServicer(llm, "test-model")
    control = OpenEngineControlServicer(llm, "test-model", inference)
    caps = pb.Capabilities()
    caps.guided.kinds.append(pb.GUIDED_DECODING_KIND_REGEX)
    cache.update(caps)
    info = await control.GetModelInfo(model_pb2.GetModelInfoRequest(), FakeServicerContext())
    assert info.generation.guided_decoding.supported
    assert list(info.generation.guided_decoding.modes) == [model_pb2.GUIDED_DECODING_MODE_REGEX]
    request = generation_pb2.GenerateRequest(request_id="guided", model="test-model", prompt="hi")
    request.guided.regex = "[ab]+"
    async for _ in inference.Generate(request, FakeServicerContext()):
        pass
    assert llm.generate_kwargs["sampling_params"].guided_decoding.regex == "[ab]+"

    llm.generate_kwargs = None
    request.guided.json_schema = "{}"
    with pytest.raises(AbortError, match="json_schema.*remote engine") as error:
        async for _ in inference.Generate(request, FakeServicerContext()):
            pass
    assert error.value.code == grpc.StatusCode.UNIMPLEMENTED
    assert llm.generate_kwargs is None

    llm.args.guided_decoding_backend = "xgrammar"
    cache.update(pb.Capabilities())
    info = await control.GetModelInfo(model_pb2.GetModelInfoRequest(), FakeServicerContext())
    assert not info.generation.guided_decoding.supported
    request.guided.regex = "[ab]+"
    with pytest.raises(AbortError, match="regex.*remote engine") as error:
        async for _ in inference.Generate(request, FakeServicerContext()):
            pass
    assert error.value.code == grpc.StatusCode.UNIMPLEMENTED
    assert llm.generate_kwargs is None

    llm._executor.capabilities = None
    with pytest.raises(AbortError, match="capabilities are unavailable") as error:
        async for _ in inference.Generate(request, FakeServicerContext()):
            pass
    assert error.value.code == grpc.StatusCode.UNAVAILABLE
    assert llm.generate_kwargs is None


@pytest.mark.parametrize("role", ["encode", "consume", "invalid", "nixl", "none", "text_only"])
def test_remote_encoder_cache_is_never_initialized(
    role: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm.grpc.openengine import encoder_nixl
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache

    monkeypatch.setenv("TRTLLM_OPENENGINE_ENCODER_TRANSFER", "nixl" if role == "nixl" else "")
    if role == "text_only":
        monkeypatch.delenv("TRTLLM_OPENENGINE_ENCODER_CACHE_DIR", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_OPENENGINE_ENCODER_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        encoder_nixl, "NixlEncoderCache", lambda *args, **kwargs: pytest.fail("NIXL initialized")
    )
    llm = _FakeLlm([])
    llm._executor = SimpleNamespace(is_external_grpc_engine=True, capabilities=CapabilityCache())
    llm.input_processor = SimpleNamespace(
        support_mm_disagg=role != "invalid", config=SimpleNamespace(model_type="qwen3_vl")
    )
    llm.args.mm_encoder_only = role in ("encode", "invalid")
    llm.args.disable_mm_encoder = role in ("consume", "text_only")
    if role in ("none", "text_only"):
        servicer = OpenEngineInferenceServicer(llm, "test-model")
        assert servicer._encoder_cache is None
        assert servicer.encoder_role == ""
        assert not servicer.supported_media_modalities
    else:
        with pytest.raises(ValueError, match="Remote OpenEngine"):
            OpenEngineInferenceServicer(llm, "test-model")
    assert not (tmp_path / ".trtllm-encoder-cache-v1").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["context_only", "generation_only"])
async def test_remote_generate_rejects_disaggregation_before_submit(phase: str) -> None:
    from tensorrt_llm.contracts.engine.v1 import bindings as engine_pb
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache

    llm = _FakeLlm([])
    caps = engine_pb.capabilities_pb2.Capabilities()
    caps.disagg.transfer_backend = "nvlink_fabric"
    llm._executor = SimpleNamespace(
        is_external_grpc_engine=True, capabilities=CapabilityCache(caps)
    )
    inference = OpenEngineInferenceServicer(llm, model="test-model")
    request = generation_pb2.GenerateRequest(
        request_id="remote-disagg", model="test-model", prompt="hello"
    )
    if phase == "context_only":
        request.extra.update({"request_type": phase})
    else:
        request.kv.session.session_id = "123"
        request.kv.session.attributes_struct.update(
            {"opaque_state": "AQ==", "first_gen_tokens": [10]}
        )
    with pytest.raises(AbortError) as error:
        async for _ in inference.Generate(request, FakeServicerContext()):
            pass
    assert error.value.code == grpc.StatusCode.UNIMPLEMENTED
    assert llm.generate_kwargs is None


def test_generate_uses_rank_hint_for_first_conversation_turn() -> None:
    """A Dynamo KV route seeds the conversation binding on its first turn."""
    llm = _FakeLlm([])
    llm.args.enable_attention_dp = True
    llm.args.tensor_parallel_size = 4
    llm.args.attention_dp_config = SimpleNamespace(kv_cache_routing_conversation_affinity=True)
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    context = FakeServicerContext(metadata=(("openengine-target-dp-rank", "2"),))
    request = generation_pb2.GenerateRequest(
        request_id="request-conversation-rank",
        model="test-model",
        prompt="hello",
    )
    request.extra.update({"conversation_id": "session-a"})

    async def collect_responses() -> None:
        async for _ in servicer.Generate(request, context):
            pass

    asyncio.run(collect_responses())

    assert llm.generate_kwargs["scheduling_params"].attention_dp_rank == 2
    assert llm.generate_kwargs["scheduling_params"].attention_dp_relax is False
    assert llm.generate_kwargs["conversation_params"].conversation_id == "session-a"


def test_generate_rejects_rank_hint_without_conversation_affinity_key() -> None:
    """Dropping an explicit rank hint must not leave placement unkeyed."""
    llm = _FakeLlm([])
    llm.args.enable_attention_dp = True
    llm.args.attention_dp_config = SimpleNamespace(kv_cache_routing_conversation_affinity=True)
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    context = FakeServicerContext(metadata=(("openengine-target-dp-rank", "1"),))
    request = generation_pb2.GenerateRequest(
        request_id="missing-conversation", model="test-model", prompt="hello"
    )

    async def collect_responses() -> None:
        async for _ in servicer.Generate(request, context):
            pass

    with pytest.raises(AbortError) as error:
        asyncio.run(collect_responses())
    assert error.value.code == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize("key", ["openengine-routing-key", "openengine-unknown-route"])
def test_generate_rejects_ignored_routing_metadata(key: str) -> None:
    """A caller's routing request must not succeed after being discarded."""
    llm = _FakeLlm([])
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    context = FakeServicerContext(metadata=((key, "parent-1"),))
    request = generation_pb2.GenerateRequest(
        request_id="unsupported-route", model="test-model", prompt="hello"
    )

    async def collect_responses() -> None:
        async for _ in servicer.Generate(request, context):
            pass

    with pytest.raises(AbortError) as error:
        asyncio.run(collect_responses())
    assert error.value.code == grpc.StatusCode.UNIMPLEMENTED


def test_generate_preserves_child_identity_and_authenticates_parent_affinity() -> None:
    """A sidecar parent hint must place the request without replacing its child ID."""
    llm = _FakeLlm([])
    llm.args.enable_attention_dp = True
    llm.args.attention_dp_config = SimpleNamespace(kv_cache_routing_conversation_affinity=True)
    servicer = OpenEngineInferenceServicer(
        llm, model="test-model", subagent_affinity_auth_key="shared-secret"
    )
    request = generation_pb2.GenerateRequest(
        request_id="child-request", model="test-model", prompt="hello"
    )
    request.extra.update({"conversation_id": "child-a", "request_type": "context_only"})
    payload = {
        "purpose": "x-trtllm-subagent-affinity-id",
        "model": "test-model",
        "request_id": "child-request",
        "conversation_id": "child-a",
        "subagent_affinity_id": "parent-1",
        "request_type": "context_only",
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    signature = "sha256=" + hmac.new(b"shared-secret", encoded, hashlib.sha256).hexdigest()

    async def send(parent: str) -> None:
        context = FakeServicerContext(
            metadata=(
                ("x-trtllm-subagent-affinity-id", parent),
                ("x-trtllm-subagent-affinity-auth", signature),
            )
        )
        async for _ in servicer.Generate(request, context):
            pass

    asyncio.run(send("parent-1"))
    assert llm.generate_kwargs["conversation_params"].conversation_id == "child-a"
    scheduling = llm.generate_kwargs["scheduling_params"]
    assert scheduling.subagent_affinity_id == "parent-1"
    assert scheduling.attention_dp_rank is None

    with pytest.raises(AbortError) as error:
        asyncio.run(send("different-parent"))
    assert error.value.code == grpc.StatusCode.INVALID_ARGUMENT


def test_generate_rejects_target_dp_rank_with_multiple_sequences() -> None:
    llm = _FakeLlm([])
    llm.args.enable_attention_dp = True
    llm.args.tensor_parallel_size = 4
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    context = FakeServicerContext(metadata=(("openengine-target-dp-rank", "2"),))
    request = generation_pb2.GenerateRequest(
        request_id="request-multi-dp-rank",
        model="test-model",
        prompt="hello",
        sampling=generation_pb2.SamplingParams(num_sequences=2),
    )

    async def collect_responses() -> None:
        async for _ in servicer.Generate(request, context):
            pass

    with pytest.raises(AbortError):
        asyncio.run(collect_responses())

    assert context.abort_code == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize(
    "value, enable_attention_dp",
    [("-1", True), ("4", True), ("not-an-integer", True), ("1", False)],
)
def test_generate_rejects_invalid_target_dp_rank(value: str, enable_attention_dp: bool) -> None:
    llm = _FakeLlm([])
    llm.args.enable_attention_dp = enable_attention_dp
    llm.args.tensor_parallel_size = 4
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    context = FakeServicerContext(metadata=(("openengine-target-dp-rank", value),))
    request = generation_pb2.GenerateRequest(
        request_id="request-invalid-dp-rank",
        model="test-model",
        prompt="hello",
    )

    async def collect_responses() -> None:
        async for _ in servicer.Generate(request, context):
            pass

    with pytest.raises(AbortError):
        asyncio.run(collect_responses())

    assert context.abort_code == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,expected",
    [("CONTEXT", server_pb2.ENGINE_ROLE_PREFILL), ("GENERATION", server_pb2.ENGINE_ROLE_DECODE)],
)
async def test_fixed_worker_role_without_profiles(role: str, expected: int) -> None:
    llm = _FakeLlm([])
    llm.check_health = lambda: True
    inference = OpenEngineInferenceServicer(llm, "test-model", fixed_role=role)
    control = OpenEngineControlServicer(llm, "test-model", inference, kv_transfer_backend="NIXL")
    info = await control.GetServerInfo(server_pb2.GetServerInfoRequest(), FakeServicerContext())
    assert info.engine_role == expected
    assert "trtllm_worker_profile_control" not in info.extra
    health = await control.Health(
        lifecycle_pb2.HealthRequest(include_inference_probe=True), FakeServicerContext()
    )
    assert health.state == lifecycle_pb2.HEALTH_STATE_READY
    request = generation_pb2.GenerateRequest(request_id="agg", model="test-model", prompt="hi")
    with pytest.raises(AbortError) as error:
        async for _ in inference.Generate(request, FakeServicerContext()):
            pass
    assert error.value.code == grpc.StatusCode.INVALID_ARGUMENT
    assert llm.generate_kwargs is None


def test_generate_context_only_ends_at_prefill_ready() -> None:
    """A context request terminates with PrefillReady and no `finished` event.

    The handoff is the terminal event for the context leg. A `finished` after it
    reads as "the request is complete" to a client, which drops the handoff so
    the decode leg never runs.
    """
    disagg = oe_disagg.DisaggregatedParams(
        request_type="context_only",
        ctx_request_id=99,
        ctx_info_endpoint="tcp://1.2.3.4:5555",
        first_gen_tokens=[10],
    )
    streaming_output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        finish_reason=None,
        stop_reason=None,
        disaggregated_params=None,
    )
    final_output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        finish_reason="length",
        stop_reason=None,
        disaggregated_params=disagg,
    )
    results = [
        SimpleNamespace(
            prompt_token_ids=[1, 2], outputs=[streaming_output], cached_tokens=0, error=None
        ),
        SimpleNamespace(
            prompt_token_ids=[1, 2],
            outputs=[
                SimpleNamespace(
                    index=0,
                    token_ids=[10],
                    text="A",
                    logprobs=[],
                    finish_reason="length",
                    stop_reason=None,
                    disaggregated_params=None,
                )
            ],
            cached_tokens=0,
            error=None,
            finished=False,
        ),
        SimpleNamespace(
            prompt_token_ids=[1, 2], outputs=[final_output], cached_tokens=0, error=None
        ),
    ]
    outcomes = []
    metrics = SimpleNamespace(
        record_outcome=lambda *args: outcomes.append(args), record_result=lambda _: None
    )
    servicer = OpenEngineInferenceServicer(
        _FakeLlm(results), model="test-model", metrics=metrics, fixed_role="CONTEXT"
    )
    request = generation_pb2.GenerateRequest(
        request_id="request-ctx",
        model="test-model",
        prompt="hello",
        stopping=generation_pb2.StoppingOptions(max_tokens=1),
    )
    request.extra.update({"request_type": "context_only"})

    async def collect_responses() -> list[generation_pb2.GenerateResponse]:
        responses = []
        async for response in servicer.Generate(request, FakeServicerContext()):
            assert outcomes == []
            responses.append(response)
        return responses

    responses = asyncio.run(collect_responses())
    events = [response.WhichOneof("event") for response in responses]

    assert events.count("prefill_ready") == 1
    assert "finished" not in events
    assert events[-1] == "prefill_ready"
    assert responses[-1].prefill_ready.kv_session.session_id == "99"
    assert outcomes == [("prefill", "completed")]


def _set_priority_metadata(request: generation_pb2.GenerateRequest) -> None:
    del request


def _set_lora_name(request: generation_pb2.GenerateRequest) -> None:
    request.lora_name = "adapter-a"


def _set_media(request: generation_pb2.GenerateRequest) -> None:
    request.media.add(url="http://example.invalid/img.png")


def _set_bypass_prefix_cache(request: generation_pb2.GenerateRequest) -> None:
    request.kv.bypass_prefix_cache = True


@pytest.mark.parametrize(
    ("field", "mutate"),
    [
        ("priority", _set_priority_metadata),
        ("lora_name", _set_lora_name),
        ("media", _set_media),
        ("bypass_prefix_cache", _set_bypass_prefix_cache),
    ],
)
def test_generate_rejects_unsupported_features_as_unimplemented(field, mutate) -> None:
    """A well-formed request for a feature this adapter cannot map is UNIMPLEMENTED.

    INVALID_ARGUMENT would tell the client its request is malformed and not worth
    retrying elsewhere; UNIMPLEMENTED says this engine cannot serve it, which is
    what lets a router try another worker. UnsupportedFeatureError subclasses
    ValueError, so the two map to the same status if the except arms are ordered
    wrongly.
    """
    servicer = OpenEngineInferenceServicer(_FakeLlm([]), model="test-model")
    # Priority arrives as metadata rather than a request field.
    metadata = (("openengine-priority", "5"),) if field == "priority" else ()
    context = FakeServicerContext(metadata=metadata)
    request = generation_pb2.GenerateRequest(
        request_id="request-unsupported",
        model="test-model",
        prompt="hello",
    )
    mutate(request)

    async def collect_responses() -> None:
        async for _ in servicer.Generate(request, context):
            pass

    with pytest.raises(AbortError):
        asyncio.run(collect_responses())

    assert context.abort_code == grpc.StatusCode.UNIMPLEMENTED


def test_first_gen_log_probs_clamp_masked_candidates() -> None:
    """Masked candidates carry -inf, which a protobuf Struct cannot hold.

    Guided decoding masks disallowed tokens to -inf. The handoff packs the first
    generated position's logprobs into a Struct, so an unclamped -inf makes the
    whole PrefillReady unserializable and the disaggregated request fails.
    """
    positions = [{7: _logprob(float("-inf"), 2), 9: _logprob(-0.5, 1)}, float("-inf")]

    packed = oe_disagg._serialize_first_gen_log_probs(positions)

    assert packed[0][0][1] == oe_formatting._MIN_LOGPROB
    assert packed[1] == oe_formatting._MIN_LOGPROB

    params = oe_disagg.DisaggregatedParams(
        request_type="context_only",
        ctx_request_id=99,
        ctx_info_endpoint="tcp://1.2.3.4:5555",
        first_gen_log_probs=positions,
    )
    resp = oe_disagg.prefill_ready_response("req-1", params, transfer_backend="NIXL")
    stored = resp.prefill_ready.kv_session.attributes_struct["first_gen_log_probs"]
    assert stored[1] == oe_formatting._MIN_LOGPROB

    restored = oe_disagg._deserialize_first_gen_log_probs(packed)
    assert restored[0][7].logprob == oe_formatting._MIN_LOGPROB
    assert restored[0][9].logprob == -0.5


def test_stalled_stream_cleanup_does_not_untrack_a_resubmission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled stream's cleanup must not untrack a newer request reusing its id.

    The watchdog drops the id so the client can retry, but the stalled generator
    is still suspended and its `finally` runs later. If that cleanup is not
    identity-guarded it removes the *replacement*, so Control.Abort reports the
    live request as already finished and shutdown skips it.
    """

    def make_result() -> SimpleNamespace:
        output = SimpleNamespace(
            index=0,
            token_ids=[10],
            text="A",
            logprobs=[],
            prompt_logprobs=[],
            finish_reason=None,
            stop_reason=None,
        )
        return SimpleNamespace(prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None)

    class _PerCallHandleLlm:
        """Unlike _FakeLlm, hands out a distinct handle per call."""

        def __init__(self) -> None:
            self.args = _fake_llm_args()
            self.tokenizer = _FakeTokenizer()
            self.handles: list[_FakeResultHandle] = []

        def generate_async(self, **kwargs: Any) -> _FakeResultHandle:
            kwargs["sampling_params"]._validate()
            handle = _FakeResultHandle([make_result()])
            self.handles.append(handle)
            return handle

    llm = _PerCallHandleLlm()
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    request = generation_pb2.GenerateRequest(request_id="dup", model="test-model", prompt="hello")

    async def scenario() -> int:
        monkeypatch.setattr(openengine_servicer, "RESPONSE_STALL_TIMEOUT_SECONDS", 0.0)
        first = servicer.Generate(request, FakeServicerContext())
        assert (await first.__anext__()).HasField("token")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        # The watchdog released the id so the client may retry it.
        assert servicer.active_request_count() == 0

        # Large timeout so the replacement's own watchdog cannot fire here.
        monkeypatch.setattr(openengine_servicer, "RESPONSE_STALL_TIMEOUT_SECONDS", 3600.0)
        second = servicer.Generate(request, FakeServicerContext())
        assert (await second.__anext__()).HasField("token")
        assert servicer.active_request_count() == 1

        assert isinstance(first, AsyncGenerator)
        await first.aclose()
        tracked_after_cleanup = servicer.active_request_count()
        aborted = servicer.abort_request_by_id("dup")
        assert isinstance(second, AsyncGenerator)
        await second.aclose()
        assert aborted, "the replacement must still be abortable"
        return tracked_after_cleanup

    assert asyncio.run(scenario()) == 1
    # The replacement's handle was aborted, not the stalled one's.
    assert llm.handles[1].aborted


def test_terminal_error_yield_is_watched_for_a_stalled_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A consumer that abandons the stream on a terminal error yield is detected.

    The watchdog only measures while a response is pending, so a yield that does
    not arm it leaves the generator suspended with the request id still
    registered and the timer rescheduling forever: GetLoad over-reports and the
    id is permanently unusable. Regression test for the defensive
    "stream ended before all outputs finished" yield, which never sets a
    finish_reason and so is reached whenever the engine closes early.
    """
    output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        prompt_logprobs=[],
        finish_reason=None,  # engine closes without finishing -> defensive path
        stop_reason=None,
    )
    result = SimpleNamespace(prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None)
    servicer = OpenEngineInferenceServicer(_FakeLlm([result]), model="test-model")
    request = generation_pb2.GenerateRequest(
        request_id="request-stalled-terminal",
        model="test-model",
        prompt="hello",
    )
    monkeypatch.setattr(openengine_servicer, "RESPONSE_STALL_TIMEOUT_SECONDS", 0.0)

    async def abandon_on_terminal_error() -> int:
        responses = servicer.Generate(request, FakeServicerContext())
        assert (await responses.__anext__()).HasField("token")
        terminal = await responses.__anext__()
        assert terminal.error.message == "generation stream ended before all outputs finished"
        # The consumer stops here: the generator stays suspended in `yield`, so
        # its `finally` never runs and only the watchdog can release the id.
        for _ in range(4):
            await asyncio.sleep(0)
        return servicer.active_request_count()

    assert asyncio.run(abandon_on_terminal_error()) == 0


def test_generation_only_requires_a_kv_session() -> None:
    """extra.request_type alone cannot address a context handoff.

    Without a kv.session every id and address field is None, so the engine waits
    out its receive timeout on the executor loop against a session no context
    worker is keyed under -- stalling every later request on that engine. This
    is the case _validate_kv_session guards, reached through the path that does
    not call it.
    """
    request = generation_pb2.GenerateRequest(request_id="r", model="m", prompt="hi")
    request.extra.update({"request_type": "generation_only"})

    with pytest.raises(ValueError, match="kv.session"):
        oe_disagg.disaggregated_params_from_request(request)


def test_context_only_via_extra_is_still_accepted() -> None:
    """The phases that need no handoff keep working through extra."""
    for request_type in ("context_only", "context_and_generation"):
        request = generation_pb2.GenerateRequest(request_id="r", model="m", prompt="hi")
        request.extra.update({"request_type": request_type})
        params = oe_disagg.disaggregated_params_from_request(request)
        assert params.request_type == request_type


def test_no_logprobs_token_infos_skip_detokenization() -> None:
    """The common streaming path builds no token or candidate strings."""

    class _ExplodingTokenizer:
        def decode(self, *a: Any, **k: Any) -> str:
            raise AssertionError("detokenization is not needed without logprobs")

    infos = oe_formatting._token_infos(_ExplodingTokenizer(), [10, 11])

    assert [info.token_id for info in infos] == [10, 11]
    assert all(info.token == "" and not info.candidates for info in infos)


@pytest.mark.parametrize("error_on_final_result", [False, True])
def test_oversized_prompt_logprobs_are_refused_not_built(error_on_final_result: bool) -> None:
    """A prompt_length * candidates blow-up is rejected, not computed.

    PromptOutput is built in one non-preemptible slice on the shared event loop,
    so an unbounded one stalls every other in-flight stream before producing a
    message too large to send.
    """
    limit = oe_formatting._MAX_PROMPT_LOGPROB_ENTRIES
    output = SimpleNamespace(
        index=0,
        token_ids=[],
        text="",
        logprobs=[],
        prompt_logprobs=[],
        finish_reason=None,
        stop_reason=None,
    )
    result = SimpleNamespace(
        prompt_token_ids=list(range(limit)),
        outputs=[output],
        cached_tokens=0,
        error=None,
    )
    state = oe_streaming._OpenEngineFormatState(
        request_id="r",
        sampling_params=SamplingParams(prompt_logprobs=2),
        tokenizer=_FakeTokenizer(),
    )

    responses = oe_streaming._format_result(result, state)

    assert len(responses) == 1
    assert responses[0].error.code == openengine_servicer.error_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert "prompt logprobs" in responses[0].error.message

    # Formatting can fail without result.error. Neither immediate completion
    # nor a later normal engine result may turn that RPC into a success.
    output.finish_reason = "length" if error_on_final_result else None
    results = [result]
    if not error_on_final_result:
        results.append(
            SimpleNamespace(
                prompt_token_ids=[1],
                outputs=[SimpleNamespace(**{**vars(output), "finish_reason": "length"})],
                cached_tokens=0,
                error=None,
            )
        )
    outcomes = []
    metrics = SimpleNamespace(
        record_outcome=lambda *args: outcomes.append(args), record_result=lambda _: None
    )
    servicer = OpenEngineInferenceServicer(_FakeLlm(results), model="test-model", metrics=metrics)
    request = generation_pb2.GenerateRequest(
        request_id="oversized-logprobs",
        model="test-model",
        prompt="hello",
        response=generation_pb2.ResponseOptions(
            return_prompt_logprobs=True,
            prompt_candidates=generation_pb2.CandidateTokenSelection(top_n=2),
        ),
    )

    async def collect_responses() -> list[generation_pb2.GenerateResponse]:
        return [response async for response in servicer.Generate(request, FakeServicerContext())]

    responses = asyncio.run(collect_responses())
    assert responses[0].HasField("error")
    assert outcomes == [("aggregated", "engine_error")]


def test_generate_reserve_failure_is_unavailable() -> None:
    """A coordination failure before submission is not an engine failure."""
    from tensorrt_llm.grpc.openengine.coordinator import CoordinationError

    class Frontend:
        async def reserve(self, request_id):
            raise CoordinationError("reservation failed")

    outcomes = []
    metrics = SimpleNamespace(record_outcome=lambda *args: outcomes.append(args))
    servicer = OpenEngineInferenceServicer(
        _FakeLlm([]), "test-model", frontend=Frontend(), metrics=metrics
    )
    context = FakeServicerContext()
    request = generation_pb2.GenerateRequest(
        request_id="reserve-failure", model="test-model", prompt="hello"
    )

    async def run():
        with pytest.raises(AbortError) as error:
            async for _ in servicer.Generate(request, context):
                pass
        assert error.value.code == grpc.StatusCode.UNAVAILABLE

    asyncio.run(run())
    assert outcomes == [("aggregated", "unavailable")]


@pytest.mark.parametrize(
    "failure,expected_status,expected_outcome",
    [
        ("cancel_release", grpc.StatusCode.CANCELLED, "cancelled"),
        ("deadline_release", grpc.StatusCode.DEADLINE_EXCEEDED, "timeout"),
        ("reject_release", grpc.StatusCode.INVALID_ARGUMENT, "rejected"),
        ("abort_submission", grpc.StatusCode.CANCELLED, "cancelled"),
    ],
)
def test_generate_cleanup_preserves_rpc_outcome(failure, expected_status, expected_outcome):
    """Real transport deadlines, cancellation, and cleanup errors retain their outcomes."""
    from tensorrt_llm.grpc.openengine.coordinator import CoordinationError

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        outcomes = []
        recorded = asyncio.Event()

        class Reservation:
            aborted = failure == "abort_submission"

            def bind(self, handle):
                pass

            async def release(self):
                entered.set()
                if failure in ("cancel_release", "deadline_release"):
                    await release.wait()
                elif failure == "reject_release":
                    raise CoordinationError("release failed")

        class Frontend:
            async def reserve(self, request_id):
                return Reservation()

        output = SimpleNamespace(
            index=0,
            token_ids=[10],
            text="A",
            logprobs=[],
            prompt_logprobs=[],
            finish_reason="length",
            stop_reason=None,
        )
        result = SimpleNamespace(
            prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None, finished=True
        )

        def record_outcome(*args):
            outcomes.append(args)
            recorded.set()

        metrics = SimpleNamespace(record_outcome=record_outcome, record_result=lambda _: None)
        servicer = OpenEngineInferenceServicer(
            _FakeLlm([result]), "test-model", frontend=Frontend(), metrics=metrics
        )
        server = grpc.aio.server()
        openengine_pb2_grpc.add_InferenceServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                request = generation_pb2.GenerateRequest(
                    request_id="cleanup",
                    model="" if failure == "reject_release" else "model",
                    prompt="hello",
                )
                call = openengine_pb2_grpc.InferenceStub(channel).Generate(
                    request, timeout=0.5 if failure == "deadline_release" else 5
                )

                async def drain():
                    try:
                        async for _ in call:
                            pass
                    except (grpc.aio.AioRpcError, asyncio.CancelledError):
                        pass

                task = asyncio.create_task(drain())
                if failure in ("cancel_release", "deadline_release"):
                    await asyncio.wait_for(entered.wait(), 3)
                    if failure == "cancel_release":
                        call.cancel()
                await task
                assert await call.code() == expected_status
                await asyncio.wait_for(recorded.wait(), 3)
                await asyncio.wait_for(server.stop(0), 3)
                assert outcomes == [("aggregated", expected_outcome)]
        finally:
            release.set()
            await server.stop(0)

    try:
        asyncio.run(run())
    finally:
        # gRPC transport cycles can retain its global poller after the loop closes.
        gc.collect()


def test_generate_aborts_the_engine_when_the_rpc_is_cancelled() -> None:
    """A cancelled RPC must abort the engine request, not just stop streaming.

    The shared context fake makes `cancelled` settable; while every copy
    hardcoded it to False this branch could not be reached by any test.
    """
    output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        prompt_logprobs=[],
        finish_reason=None,
        stop_reason=None,
    )
    result = SimpleNamespace(prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None)
    llm = _FakeLlm([result, result])
    outcomes = []
    metrics = SimpleNamespace(record_outcome=lambda *args: outcomes.append(args))
    servicer = OpenEngineInferenceServicer(llm, model="test-model", metrics=metrics)
    context = FakeServicerContext()
    request = generation_pb2.GenerateRequest(
        request_id="cancelled-1", model="test-model", prompt="hello"
    )

    async def cancel_after_first() -> None:
        responses = servicer.Generate(request, context)
        assert (await responses.__anext__()).HasField("token")
        context.is_cancelled = True
        with pytest.raises(StopAsyncIteration):
            await responses.__anext__()

    asyncio.run(cancel_after_first())

    assert llm.result_handle.aborted
    assert servicer.active_request_count() == 0
    assert outcomes == [("aggregated", "cancelled")]


@pytest.mark.parametrize("detokenize", [None, True, False])
def test_generate_forwards_conversation_id(detokenize: bool | None) -> None:
    """Conversation affinity survives the OpenEngine transport boundary."""
    output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="" if detokenize is False else "A",
        logprobs=[],
        finish_reason="length",
        stop_reason=None,
    )
    result = SimpleNamespace(prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None)
    llm = _FakeLlm([result])
    llm.args.enable_attention_dp = True
    llm.args.tensor_parallel_size = 4
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    context = FakeServicerContext()
    request = generation_pb2.GenerateRequest(
        request_id="request-conversation",
        model="test-model",
        prompt="hello",
    )
    request.extra.update({"conversation_id": " conversation-session "})
    if detokenize is not None:
        request.extra.update({"detokenize": detokenize})

    async def collect_responses() -> list[generation_pb2.GenerateResponse]:
        return [response async for response in servicer.Generate(request, context)]

    responses = asyncio.run(collect_responses())

    assert llm.generate_kwargs["conversation_params"].conversation_id == "conversation-session"
    assert llm.generate_kwargs["sampling_params"].detokenize is (detokenize is not False)
    assert [response.WhichOneof("event") for response in responses] == ["token", "finished"]
    assert [token.token_id for token in responses[0].token.tokens] == [10]
    assert responses[0].token.text == output.text
    assert responses[1].usage.completion_tokens == 1


def test_detokenize_extension_rejects_string_boolean() -> None:
    """A string 'false' must not silently enable detokenization through coercion."""
    request = generation_pb2.GenerateRequest()
    request.extra.update({"detokenize": "false"})
    with pytest.raises(ValueError, match="extra.detokenize must be a boolean"):
        sampling_params_from_request(request)


@pytest.mark.parametrize("supports_conv", [False, True])
def test_remote_engine_conversation_id_filtered_by_capability(supports_conv: bool) -> None:
    """Forward conversation_params to the engine client; RequestMapper filters it by capability."""
    from tensorrt_llm.contracts.engine.v1 import bindings as engine_pb
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
    from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import RequestMapper

    output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        finish_reason="length",
        stop_reason=None,
    )
    result = SimpleNamespace(prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None)
    cache = CapabilityCache(
        engine_pb.capabilities_pb2.Capabilities(
            sched=engine_pb.capabilities_pb2.SchedulingCapabilities(conversation_id=supports_conv)
        )
    )
    llm = _FakeLlm([result])
    llm._executor = SimpleNamespace(
        is_external_grpc_engine=True,
        capabilities=cache,
    )
    servicer = OpenEngineInferenceServicer(llm, model="test-model")
    context = FakeServicerContext()
    request = generation_pb2.GenerateRequest(
        request_id="request-remote-conv",
        model="test-model",
        prompt="hello",
    )
    request.extra.update({"conversation_id": "conv-1"})

    async def collect() -> list[generation_pb2.GenerateResponse]:
        return [response async for response in servicer.Generate(request, context)]

    asyncio.run(collect())
    conv = llm.generate_kwargs["conversation_params"]
    assert conv is not None and conv.conversation_id == "conv-1"
    wire_request = (
        RequestMapper(cache, tokenizer=llm.tokenizer)
        .prepare_request(
            handle=1,
            prompt_token_ids=[1],
            sampling_params=SimpleNamespace(max_tokens=4, end_id=2),
            conversation_params=conv,
        )
        .request
    )
    if supports_conv:
        assert wire_request.sched.conversation_id == "conv-1"
    else:
        assert not wire_request.sched.HasField("conversation_id")


@pytest.mark.parametrize(
    "exc,expected_code,expected_outcome",
    [
        (
            RequestRejectedError(
                "One-model speculative decoding returns only the sampled token's logprob."
            ),
            grpc.StatusCode.INVALID_ARGUMENT,
            "rejected",
        ),
        (
            EngineRequestError(common_pb2.ERROR_CODE_INVALID_ARGUMENT, "bad argument"),
            grpc.StatusCode.INVALID_ARGUMENT,
            "rejected",
        ),
        (
            EngineValidationError("context too long", code=common_pb2.ERROR_CODE_CONTEXT_TOO_LONG),
            grpc.StatusCode.INVALID_ARGUMENT,
            "rejected",
        ),
        (ValueError("invalid sampling param"), grpc.StatusCode.INVALID_ARGUMENT, "rejected"),
        (
            RequestError("multimodal to_tensor failed"),
            grpc.StatusCode.INTERNAL,
            "engine_error",
        ),
        (
            EngineRequestError(common_pb2.ERROR_CODE_INVALID_ARGUMENT, "fatal", engine_fatal=True),
            grpc.StatusCode.INTERNAL,
            "engine_error",
        ),
        (
            EngineRequestError(common_pb2.ERROR_CODE_DRAINING, "engine draining"),
            grpc.StatusCode.INTERNAL,
            "engine_error",
        ),
        (
            EngineRequestError(common_pb2.ERROR_CODE_INTERNAL, "engine fault"),
            grpc.StatusCode.INTERNAL,
            "engine_error",
        ),
        (
            EngineRequestError(common_pb2.ERROR_CODE_ENGINE_DEAD, "engine dead"),
            grpc.StatusCode.INTERNAL,
            "engine_error",
        ),
        (TypeError("unexpected keyword argument"), grpc.StatusCode.INTERNAL, "engine_error"),
        (RuntimeError("engine submission crash"), grpc.StatusCode.INTERNAL, "engine_error"),
    ],
)
def test_generate_submission_error_status_mapping(
    exc: Exception, expected_code: grpc.StatusCode, expected_outcome: str
) -> None:
    """Pre-acceptance client rejections map to INVALID_ARGUMENT; engine faults report INTERNAL."""
    outcomes = []
    metrics = SimpleNamespace(record_outcome=lambda *args: outcomes.append(args))
    llm = _FakeLlm([])

    def _fail(**kwargs: Any) -> Any:
        raise exc

    llm.generate_async = _fail
    servicer = OpenEngineInferenceServicer(llm, model="test-model", metrics=metrics)
    request = generation_pb2.GenerateRequest(
        request_id="req-submit-err", model="test-model", prompt="hello"
    )

    async def run() -> None:
        with pytest.raises(AbortError) as error:
            async for _ in servicer.Generate(request, FakeServicerContext()):
                pass
        assert error.value.code == expected_code
        assert str(exc) in error.value.details

    asyncio.run(run())
    assert outcomes == [("aggregated", expected_outcome)]


def test_generate_worker_event_loop_error_reports_internal() -> None:
    """Stored worker event-loop crashes report INTERNAL and engine_error on submission."""
    outcomes: list[tuple[str, str]] = []
    metrics = SimpleNamespace(record_outcome=lambda *args: outcomes.append(args))
    llm = _FakeLlm([])

    class _CrashedWorkerStub:
        _native_checkpoint = BaseWorker._native_checkpoint
        _is_checkpoint_leader = BaseWorker._is_checkpoint_leader
        start_thread = GenerationExecutorWorker.start_thread
        start = GenerationExecutorWorker.start
        submit = BaseWorker.submit

        def __init__(self, err: BaseException) -> None:
            self.rank = 0
            self.engine = SimpleNamespace(
                can_enqueue_requests=lambda: True,
                _event_loop_error=err,
            )
            self.await_response_thread = SimpleNamespace(ident=1, is_alive=lambda: False)

    worker = _CrashedWorkerStub(RuntimeError("kv cache OOM"))

    def _submit(**kwargs: Any) -> Any:
        return worker.submit(GenerationRequest([1], kwargs["sampling_params"]))

    llm.generate_async = _submit
    servicer = OpenEngineInferenceServicer(llm, model="test-model", metrics=metrics)
    request = generation_pb2.GenerateRequest(
        request_id="req-event-loop-err", model="test-model", prompt="hello"
    )

    async def run() -> None:
        with pytest.raises(AbortError) as error:
            async for _ in servicer.Generate(request, FakeServicerContext()):
                pass
        assert error.value.code == grpc.StatusCode.INTERNAL
        assert "kv cache OOM" in error.value.details

    asyncio.run(run())
    assert outcomes == [("aggregated", "engine_error")]


@pytest.mark.asyncio
@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize(
    "engine_routing,role,size",
    [(False, "CONTEXT", 2), (True, "CONTEXT", 2), (True, "GENERATION", 8)],
)
async def test_worker_profile_control_drains_and_fences_generate(engine_routing, role, size):
    from threading import Event

    from grpc_health.v1 import health_pb2
    from health_client import AsyncHealthStub

    from tensorrt_llm.grpc.openengine.bindings import worker_profile_pb2 as pb
    from tensorrt_llm.grpc.openengine.bindings import worker_profile_pb2_grpc
    from tensorrt_llm.grpc.openengine.server import OpenEngineServer
    from tensorrt_llm.llmapi.worker_profiles import ExecutionProfile
    from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers

    prefill = role == "CONTEXT"
    profiles = [
        ExecutionProfile("dep", role, True, 8, 1024),
        ExecutionProfile("tep", role, False, 4, 1024),
    ]
    started, finish = asyncio.Event(), asyncio.Event()
    commit = Event()
    activations = []

    class StreamingHandle(_FakeResultHandle):
        async def __aiter__(self):
            started.set()
            await finish.wait()
            async for result in super().__aiter__():
                yield result

    def collective(method, args):
        if method == "configure_worker_profiles":
            assert args[0] == profiles
            return [None]
        assert method == "switch_worker_profile"
        name, epoch, _ = args
        activations.append((name, epoch))
        if epoch == 3:
            if activations.count((name, epoch)) == 1:
                return [None]  # No rank committed before the KV drain deadline.
            raise RuntimeError("uncertain rank commit")
        assert commit.wait(10)
        return [
            [
                dict(
                    rank=i,
                    epoch=epoch,
                    profile_name=name,
                    role=role,
                    enable_attention_dp=name == "dep",
                    attention_tp=1 if name == "dep" else size,
                    attention_dp_rank=i if name == "dep" else 0,
                )
                for i in range(size)
            ]
        ]

    llm = _FakeLlm([])
    llm.args = _fake_llm_args(
        tensor_parallel_size=size,
        enable_attention_dp=True,
        cache_transceiver_config=SimpleNamespace(backend="NIXL"),
    )
    llm.check_health = lambda: True
    llm._collective_rpc = collective
    handoff = oe_disagg.DisaggregatedParams(
        ctx_dp_rank=1,
        request_type="context_only",
        ctx_request_id=99,
        ctx_info_endpoint="tcp://1.2.3.4:5555",
        first_gen_tokens=[10],
    )
    output = SimpleNamespace(
        index=0,
        token_ids=[10],
        text="A",
        logprobs=[],
        finish_reason="length",
        stop_reason=None,
        disaggregated_params=handoff if prefill else None,
    )
    llm.result_handle = StreamingHandle(
        [SimpleNamespace(prompt_token_ids=[1], outputs=[output], cached_tokens=0, error=None)]
    )
    server = OpenEngineServer(
        "127.0.0.1",
        0,
        llm,
        "model",
        worker_profiles=profiles,
        engine_managed_routing=engine_routing,
        runtime_control_api_key="test-control",
    )
    await server.start()

    def signed(method, request):
        headers = build_runtime_control_auth_headers(
            "test-control",
            "POST",
            f"/trtllm.openengine.v1.WorkerProfileControl/{method}",
            request.SerializeToString(deterministic=True),
        )
        return tuple(headers.items())

    async def rejected(call, code):
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await call
        assert error.value.code() == code

    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{server.port}") as channel:
            rpc = worker_profile_pb2_grpc.WorkerProfileControlStub(channel)
            control = openengine_pb2_grpc.ControlStub(channel)
            inference = openengine_pb2_grpc.InferenceStub(channel)
            query = pb.GetWorkerProfileRequest()

            def get():
                return rpc.GetWorkerProfile(
                    query, metadata=signed("GetWorkerProfile", query), timeout=5
                )

            def switch(req):
                return rpc.SwitchWorkerProfile(
                    req, metadata=signed("SwitchWorkerProfile", req), timeout=5
                )

            await rejected(rpc.GetWorkerProfile(query), grpc.StatusCode.UNAUTHENTICATED)
            signature = signed("GetWorkerProfile", query)
            initial = await rpc.GetWorkerProfile(query, metadata=signature)
            await rejected(
                rpc.GetWorkerProfile(query, metadata=signature), grpc.StatusCode.UNAUTHENTICATED
            )
            assert initial.data_parallel_size == size and initial.active_profile == "dep"
            cmd = pb.SwitchWorkerProfileRequest(
                worker_id=initial.worker_id, target_profile="tep", operation_id="op"
            )
            await rejected(switch(cmd), grpc.StatusCode.INVALID_ARGUMENT)
            cmd.expected_epoch = 0
            await rejected(rpc.SwitchWorkerProfile(cmd), grpc.StatusCode.UNAUTHENTICATED)
            request = generation_pb2.GenerateRequest(
                request_id="ctx",
                model="model",
                prompt="hi",
                stopping=generation_pb2.StoppingOptions(max_tokens=1),
            )
            if prefill:
                request.extra.update({"request_type": "context_only"})
            else:
                ready = oe_disagg.prefill_ready_response("ctx", handoff, "NIXL")
                request.kv.session.CopyFrom(ready.prefill_ready.kv_session)
            old = (("x-trtllm-worker-profile", f"{initial.worker_id}/0"),)
            info_req = server_pb2.GetServerInfoRequest()
            before = await control.GetServerInfo(info_req)
            assert before.parallelism.data_parallel_size == (1 if engine_routing else size)
            assert before.capacity.max_running_requests == (4 if engine_routing else 8)
            assert before.extra["trtllm_supports_dp_rank_targeting"] is (not engine_routing)

            async def check_health(service, serving):
                status = await AsyncHealthStub(channel).Check(
                    health_pb2.HealthCheckRequest(service=service), timeout=5
                )
                assert status.status == (
                    health_pb2.HealthCheckResponse.SERVING
                    if serving
                    else health_pb2.HealthCheckResponse.NOT_SERVING
                )

            async def check_transition(state, running):
                async with asyncio.timeout(5):
                    while (await get()).state != state:
                        await asyncio.sleep(0.01)
                await rejected(
                    inference.Generate(request, metadata=() if engine_routing else old).read(),
                    grpc.StatusCode.FAILED_PRECONDITION,
                )
                if engine_routing:
                    await server._refresh_inference_health()
                    await check_health("liveness", True)
                    await check_health("inference", False)
                    assert await control.GetServerInfo(info_req) == before
                    load = await control.GetLoad(server_pb2.GetLoadRequest(include_per_rank=True))
                    assert load.instance_id == before.instance_id
                    assert load.running_requests == running and not load.ranks
                    assert load.timestamp_unix_nanos > 0

            if engine_routing:
                await rejected(
                    inference.Generate(
                        request, metadata=(("openengine-target-dp-rank", "1"),)
                    ).read(),
                    grpc.StatusCode.INVALID_ARGUMENT,
                )
            else:
                await rejected(
                    inference.Generate(request).read(), grpc.StatusCode.FAILED_PRECONDITION
                )
            metadata = (("openengine-target-dp-rank", "0"),) if engine_routing else old
            stream = inference.Generate(request, metadata=metadata, timeout=15)
            await asyncio.wait_for(started.wait(), 5)
            assert llm.generate_kwargs["disaggregated_params"].worker_assignment == old[0][1]
            assert llm.generate_kwargs["scheduling_params"] is None
            if not prefill:
                assert llm.generate_kwargs["disaggregated_params"].ctx_dp_rank == 1
            pending = switch(cmd)
            await check_transition("DRAINING", running=1)
            assert not activations
            pending.cancel()
            finish.set()
            ready = [r async for r in stream][-1]
            event = "prefill_ready" if prefill else "finished"
            assert ready.WhichOneof("event") == event
            if prefill:
                assert ready.prefill_ready.kv_session.dp_rank == 1
            await check_transition("SWITCHING", running=0)
            commit.set()
            result = await switch(cmd)
            assert activations == [("tep", 1)]
            assert result.worker == await get()
            assert result.worker.profile_epoch == 1 and result.worker.data_parallel_size == 1
            assert [(r.rank, r.epoch, r.attention_tp) for r in result.receipts] == [
                (rank, 1, size) for rank in range(size)
            ]
            assert await switch(cmd) == result
            info = await control.GetServerInfo(server_pb2.GetServerInfoRequest())
            assert info.parallelism.data_parallel_size == 1
            assert info.engine_role == (
                server_pb2.ENGINE_ROLE_PREFILL if prefill else server_pb2.ENGINE_ROLE_DECODE
            )
            await rejected(
                inference.Generate(request, metadata=old).read(),
                grpc.StatusCode.FAILED_PRECONDITION,
            )
            new = (("x-trtllm-worker-profile", f"{initial.worker_id}/1"),)
            await rejected(
                inference.Generate(
                    request, metadata=new + (("openengine-target-dp-rank", "1"),)
                ).read(),
                grpc.StatusCode.INVALID_ARGUMENT,
            )
            if engine_routing:
                assert info == before
                await server._refresh_inference_health()
                await check_health("inference", True)
            resumed = inference.Generate(request, metadata=() if engine_routing else new, timeout=5)
            assert [r.WhichOneof("event") async for r in resumed][-1] == event
            assert llm.generate_kwargs["disaggregated_params"].worker_assignment == new[0][1]
            cmd.target_profile = "dep"
            await rejected(switch(cmd), grpc.StatusCode.FAILED_PRECONDITION)
            cmd.operation_id = "next"
            await rejected(switch(cmd), grpc.StatusCode.FAILED_PRECONDITION)
            cmd.expected_epoch = 1
            restored = await switch(cmd)
            assert restored.worker.profile_epoch == 2 and restored.worker.data_parallel_size == size
            assert [r.attention_dp_rank for r in restored.receipts] == list(range(size))
            assert await control.GetServerInfo(info_req) == before
            cmd.target_profile = "tep"
            cmd.expected_epoch = 2
            cmd.operation_id = "drain-timeout"
            await rejected(switch(cmd), grpc.StatusCode.DEADLINE_EXCEEDED)
            assert await get() == restored.worker
            cmd.operation_id = "uncertain"
            await rejected(switch(cmd), grpc.StatusCode.INTERNAL)
            assert (await get()).state == "FAILED"
            if engine_routing:
                await server._refresh_inference_health()
                await check_health("liveness", False)
                await rejected(control.GetServerInfo(info_req), grpc.StatusCode.UNAVAILABLE)
                await rejected(
                    control.GetLoad(server_pb2.GetLoadRequest()), grpc.StatusCode.UNAVAILABLE
                )
            await rejected(
                inference.Generate(request, metadata=() if engine_routing else new).read(),
                grpc.StatusCode.FAILED_PRECONDITION,
            )
    finally:
        commit.set()
        finish.set()
        await server.stop(grace=0)
