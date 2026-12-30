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
"""Requests stop alone on NaN or +inf logits (TorchSampler), NaN or +-inf verify rows (SpecSampler)."""

import pickle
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
from tensorrt_llm._torch.speculative import interface
from tensorrt_llm._torch.speculative.interface import (
    NONFINITE_REQUEST_FLAGS_KEY,
    SpecMetadata,
    SpecWorkerBase,
)
from tensorrt_llm._torch.speculative.pard import PARDWorker
from tensorrt_llm._torch.speculative.spec_sampler_base import SpecSampler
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


@pytest.mark.parametrize("speculative", [False, True], ids=["torch_sampler", "spec_decoder"])
@pytest.mark.parametrize(
    ("load_format", "fails"), [(LoadFormat.AUTO, True), (LoadFormat.DUMMY, False)]
)
def test_dummy_weights_turn_the_check_off(
    load_format: LoadFormat, fails: bool, speculative: bool
) -> None:
    spec_config = (
        SimpleNamespace(spec_dec_mode=SimpleNamespace(has_spec_decoder=lambda: True))
        if speculative
        else None
    )
    engine = SimpleNamespace(max_seq_len=32, spec_config=spec_config, model=None)
    llm_args = SimpleNamespace(
        load_format=load_format,
        sampler_force_async_worker=False,
        disable_overlap_scheduler=True,
        enable_speculative_beam_history_d2h=False,
    )
    with (
        patch.object(_util, "resolve_max_num_sequences", return_value=NUM_REQUESTS),
        patch.object(_util, "get_spec_decoder", lambda args, config: TorchSampler(args)),
        patch.object(_util, "runtime_hooks_of"),
    ):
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


class _Worker(SpecWorkerBase):
    """A worker whose step returns fixed outputs, so ``SpecWorkerBase.forward`` alone is under test."""

    def __init__(self, outputs: dict) -> None:
        torch.nn.Module.__init__(self)
        self.outputs = outputs

    @property
    def max_draft_len(self) -> int:
        return 3

    def _forward_impl(self, *args: object, **kwargs: object) -> dict:
        return self.outputs


@pytest.mark.parametrize(
    ("bad_row", "layout", "bad_value"),
    [
        *[("context", "uniform", value) for value in (float("nan"), float("inf"), float("-inf"))],
        *[
            (bad_row, layout, float("nan"))
            for bad_row in ("window_start", "window_end")
            for layout in ("uniform", "tree", "ragged")
        ],
        *[
            (bad_row, "uniform", float("nan"))
            for bad_row in ("peer_rank", "peer_rank_engine", "padding", "finished", "check_off")
        ],
    ],
)
def test_speculative_decoding_stops_only_the_request_with_nonfinite_rows(
    bad_row: str, layout: str, bad_value: float
) -> None:
    """A chunking context, a last-chunk context, then generation requests, through the worker's forward.

    Generation requests verify ``draft_len + 1`` rows each (uniform), a 5-node tree each, or ragged windows of 4 and 2.
    ``peer_rank`` holds the bad row only on the other rank of a TP2 group (this rank's rows are all finite),
    which must fail the request too; ``peer_rank_engine`` does so for a worker without its own mapping (SA),
    which agrees over the engine's.
    ``padding``, ``finished`` and ``check_off`` flag the last generation request too, but it is a CUDA graph
    padding request, already finished, or the check is off (dummy weights): no request fails.
    """
    draft_len = 3
    width = draft_len + 1
    requests = _requests(SamplingParams())
    # Slots out of batch order: flags follow the batch, tokens the slot.
    for request, slot in zip(requests, (2, 0, 1)):
        request.py_seq_slot = slot
    for request in requests[1:]:
        request.py_draft_tokens = [7] * draft_len
    chunking = LlmRequest(
        request_id=NUM_REQUESTS,
        max_new_tokens=8,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        seq_slot=NUM_REQUESTS,
        is_streaming=False,
    )
    batch = ScheduledRequests()
    batch.context_requests_chunking = [chunking]
    batch.context_requests_last_chunk = requests[:1]
    batch.generation_requests = requests[1:]
    windows = {"uniform": [width, width], "tree": [5, 5], "ragged": [4, 2]}[layout]
    gen_starts = [2, 2 + windows[0]]
    num_rows = 2 + sum(windows)
    # Padding rows past num_tokens, and a gather that skips row 1, as a model's own rows would.
    hidden = torch.randn(num_rows + 3, 8, device="cuda")
    gather_ids = torch.tensor([0, *range(2, num_rows + 1)], device="cuda")
    # The chunking context is not sampled, so its row fails no request; a row outside the gather fails none either.
    peer = bad_row in ("peer_rank", "peer_rank_engine")
    if not peer:
        hidden[0, 1] = bad_value
        hidden[1, 1] = bad_value
    # The sampled context's row, the first verified row of the last generation request, or the last
    # verified row of the first one.
    exempt = bad_row in ("padding", "finished", "check_off")
    bad = {"context": 0, "window_end": 1}.get(bad_row, NUM_REQUESTS - 1)
    row = {"context": 1, "window_end": gen_starts[0] + windows[0] - 1}.get(bad_row, gen_starts[-1])
    requests[bad].is_cuda_graph_dummy = bad_row == "padding"
    if not peer:
        hidden[gather_ids[row], 2] = bad_value
    rows = NUM_REQUESTS + 1
    ragged = layout == "ragged"
    # A flagged request's outputs come from non-finite rows. Its accepted count is valid here, so applying it
    # would show; under ragged windows it is out of range, which the window check must not reject.
    lens = [1, 1, 2, 2]
    if not exempt and ragged:
        lens[bad + 1] = 0
    outputs = {
        "new_tokens": torch.full((rows, width), 9, dtype=torch.int32, device="cuda"),
        "new_tokens_lens": torch.tensor(lens, dtype=torch.int32, device="cuda"),
        "next_draft_tokens": torch.zeros((rows, draft_len), dtype=torch.int32, device="cuda"),
        "next_new_tokens": torch.zeros((rows, width), dtype=torch.int32, device="cuda"),
    }
    if ragged:
        # The executed windows a ragged worker publishes, in output-row order.
        outputs["verify_lens"] = torch.tensor([1, 1, *windows], dtype=torch.int32, device="cuda")
        outputs["verify_lens_in_output_order"] = True
    spec_metadata = SpecMetadata(
        max_num_requests=rows,
        max_draft_len=draft_len,
        max_total_draft_tokens=draft_len,
        gather_ids=gather_ids,
        runtime_tokens_per_gen_step=5 if layout == "tree" else width,
        verify_lens=torch.tensor(windows, device="cuda") if ragged else None,
        qo_indptr=torch.tensor([0, 4, 6], dtype=torch.int32, device="cuda") if ragged else None,
    )
    attn_metadata = SimpleNamespace(
        num_contexts=2,
        num_tokens=num_rows + 1,
        has_spec_dec_saved_state=False,
        mapping=Mapping(),
    )
    worker = _Worker(outputs)
    # The worker's own TP2 mapping wins over the engine's: this rank's flags meet a peer that is healthy, or
    # (peer_rank) holds the bad row; a worker without one (peer_rank_engine) agrees over the engine's. The exempt
    # cases run attention DP, whose ranks own their requests: no collective.
    tp_mapping = Mapping(world_size=2, tp_size=2, enable_attention_dp=exempt)
    if bad_row == "peer_rank_engine":
        attn_metadata.mapping = tp_mapping
    else:
        worker.mapping = tp_mapping

    def allgather(flags: torch.Tensor, mapping: Mapping, dim: int) -> torch.Tensor:
        assert not exempt and mapping is tp_mapping
        peer_flags = torch.zeros_like(flags)
        peer_flags[row] = int(peer)
        return torch.cat((flags, peer_flags), dim)

    with patch("tensorrt_llm._torch.distributed.ops.allgather", allgather):
        if layout == "tree":
            # Workers also take (input_ids, position_ids, hidden_states, ...) positionally.
            worker(None, None, hidden, attn_metadata=attn_metadata, spec_metadata=spec_metadata)
        else:
            worker(hidden_states=hidden, attn_metadata=attn_metadata, spec_metadata=spec_metadata)
    sampler = SpecSampler(
        TorchSampler.Args(
            max_seq_len=32,
            max_draft_len=draft_len,
            max_num_sequences=rows,
            max_beam_width=1,
            max_total_draft_tokens=draft_len,
            disable_overlap_scheduler=True,
        )
    )
    sampler.fail_nonfinite_logits = bad_row != "check_off"
    state = sampler.sample_async(batch, outputs, num_context_logits_prefix_sum=[0])
    if bad_row == "finished":
        requests[bad].state = LlmRequestState.GENERATION_COMPLETE
    bad_prior_state = requests[bad].state
    bad_prior_iter = requests[bad].py_decoding_iter
    # Under pipeline parallelism, a stage that did not sample updates from a pickled copy of the host tensors.
    state.sampler_event.synchronize()
    state.host = pickle.loads(pickle.dumps(state.host))
    # A step with a flagged request never takes the native updater, which would apply every token.
    with patch.object(SpecSampler, "_update_requests_native", return_value=False) as native:
        sampler.update_requests(state)

    assert state.nonfinite_requests == ([] if exempt else [requests[bad]])
    assert native.called == exempt
    assert requests[bad].state == bad_prior_state
    if not exempt:
        assert requests[bad].py_decoding_iter == bad_prior_iter
    assert [request.get_num_tokens(0) for request in requests] == [
        3 if i == bad and bad_row != "padding" and bad_row != "check_off" else 4 if i == 0 else 5
        for i in range(NUM_REQUESTS)
    ]


@pytest.mark.parametrize("check", ["inline", "beside_passes", "beside_declined", "beside_own_rows"])
def test_captured_speculative_steps_flag_each_replays_own_rows(check: str) -> None:
    """Every replay of the captured worker step flags its own rows: check inline, beside the passes (with an exchange,
    a declined one, or an attention-DP group's own rows); the peer rank flags the first request's second row."""
    hidden = torch.zeros(4, 8, device="cuda")
    spec_metadata = SpecMetadata(
        max_num_requests=2,
        max_draft_len=1,
        max_total_draft_tokens=1,
        gather_ids=torch.arange(4, device="cuda"),
        skip_verify_row_gather=True,
        runtime_tokens_per_gen_step=2,
    )
    tp = check != "inline"
    attn_metadata = SimpleNamespace(
        num_contexts=0,
        num_tokens=4,
        has_spec_dec_saved_state=False,
        mapping=Mapping(world_size=2, tp_size=2, enable_attention_dp=check == "beside_own_rows")
        if tp
        else Mapping(),
    )
    outputs = {
        "new_tokens": torch.zeros((2, 2), dtype=torch.int32, device="cuda"),
        "new_tokens_lens": torch.ones(2, dtype=torch.int32, device="cuda"),
    }
    main_stream = torch.cuda.Stream()

    class _BusyWorker(_Worker):
        def _forward_impl(self, *args: object, **kwargs: object) -> dict:
            assert torch.cuda.current_stream() == main_stream
            torch.cuda._sleep(1 << 20)
            return self.outputs

    worker = _BusyWorker(outputs)
    peer = torch.tensor([False, True, False, False], device="cuda")

    def exchange(flags: torch.Tensor) -> torch.Tensor | None:
        return None if check == "beside_declined" else flags | peer

    def allgather(flags: torch.Tensor, mapping: Mapping, dim: int) -> torch.Tensor:
        assert check == "beside_declined" and torch.cuda.current_stream() == main_stream
        return torch.cat((flags, peer), dim)

    if tp:
        worker.enable_nonfinite_flags_op(
            None if check == "beside_own_rows" else exchange, beside_passes=True
        )

    def step() -> None:
        worker(hidden_states=hidden, attn_metadata=attn_metadata, spec_metadata=spec_metadata)

    main_stream.wait_stream(torch.cuda.current_stream())
    with patch("tensorrt_llm._torch.distributed.ops.allgather", allgather):
        with torch.cuda.stream(main_stream):
            step()
        torch.cuda.current_stream().wait_stream(main_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=main_stream):
            step()

    flags = []
    for bad_row in (1, 2):
        hidden.zero_()
        hidden[bad_row, 0] = float("nan")
        graph.replay()
        flags.append(outputs[NONFINITE_REQUEST_FLAGS_KEY].tolist())
    shared = tp and check != "beside_own_rows"
    expected = [[True, False], [True, True]] if shared else [[True, False], [False, True]]
    assert flags == expected


@pytest.mark.parametrize("case", ["identity", "padded", "context_only", "ragged_mismatch"])
def test_nonfinite_flags_follow_the_step_layout(case: str) -> None:
    """Flags on a single GPU (no collective) for the steps the request test does not build.

    ``identity`` checks a generation-only step in place, with finite first-request rows whose plain sum overflows,
    and ``padded`` must still gather past padding rows.
    ``context_only`` has no generation requests. ``ragged_mismatch`` has windows that do not fit the batch, so
    it publishes nothing.
    """
    contexts = 2 if case == "context_only" else 0
    hidden = torch.zeros(6 if case == "padded" else 4, 8, device="cuda")
    # Row 3 is the last row of the second request (generation, or the sampled row of a context).
    # Padding row 4 is outside the gather.
    hidden[4 if case == "padded" else 3, 0] = float("nan")
    if case == "identity":
        hidden[:2] = 3e38
    gather_ids = torch.tensor([0, 3] if contexts else [0, 1, 2, 3], device="cuda")
    batch = 2
    spec_metadata = SpecMetadata(
        max_num_requests=batch,
        max_draft_len=1,
        max_total_draft_tokens=1,
        gather_ids=gather_ids,
        skip_verify_row_gather=True,
        runtime_tokens_per_gen_step=2,
        verify_lens=torch.tensor([2, 2], device="cuda") if case == "ragged_mismatch" else None,
        qo_indptr=torch.tensor([0, 2], device="cuda") if case == "ragged_mismatch" else None,
    )
    attn_metadata = SimpleNamespace(num_contexts=contexts, num_tokens=4)
    outputs = {
        "new_tokens": torch.zeros((batch, 2), dtype=torch.int32, device="cuda"),
        "new_tokens_lens": torch.ones(batch, dtype=torch.int32, device="cuda"),
    }

    def allgather(*args: object, **kwargs: object) -> None:
        raise AssertionError("a single GPU has no collective")

    with patch("tensorrt_llm._torch.distributed.ops.allgather", allgather):
        flags = interface._nonfinite_row_flags(hidden, attn_metadata, spec_metadata, Mapping())
        interface._publish_nonfinite_request_flags(outputs, flags, spec_metadata, contexts)

    expected = {"identity": [False, True], "padded": [False, False], "context_only": [False, True]}
    published = outputs.get(NONFINITE_REQUEST_FLAGS_KEY)
    assert (None if published is None else published.tolist()) == expected.get(case)


class _PardStep(PARDWorker):
    """PARD with its step returning fixed outputs, so its verified-row count reaches ``SpecWorkerBase.forward``."""

    def __init__(self, outputs: dict) -> None:
        torch.nn.Module.__init__(self)
        self.outputs = outputs

    def _forward_impl(self, *args: object, **kwargs: object) -> dict:
        return self.outputs


@pytest.mark.parametrize("bad_row, flagged", [(2, True), (3, False)])
def test_pard_flags_only_the_rows_it_verifies(bad_row: int, flagged: bool) -> None:
    """PARD verifies the first K + 1 of each request's 2K rows, so its trailing mask rows fail no request."""
    K = 2
    hidden = torch.zeros(2 * K, 8, device="cuda")
    hidden[bad_row, 0] = float("nan")
    spec_metadata = SpecMetadata(
        max_num_requests=1,
        max_draft_len=K,
        max_total_draft_tokens=K,
        gather_ids=torch.arange(2 * K, device="cuda"),
        runtime_draft_len=K,
        runtime_tokens_per_gen_step=2 * K,
    )
    outputs = {
        "new_tokens": torch.zeros((1, K + 1), dtype=torch.int32, device="cuda"),
        "new_tokens_lens": torch.ones(1, dtype=torch.int32, device="cuda"),
    }
    attn_metadata = SimpleNamespace(
        num_contexts=0, num_tokens=2 * K, has_spec_dec_saved_state=False
    )

    _PardStep(outputs)(
        hidden_states=hidden, attn_metadata=attn_metadata, spec_metadata=spec_metadata
    )

    assert outputs[NONFINITE_REQUEST_FLAGS_KEY].tolist() == [flagged]
