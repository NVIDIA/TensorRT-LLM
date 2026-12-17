# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's logits post-processor walk with ``LLM(batched_logits_processor=...)``.

Requests that set ``SamplingParams.apply_batched_logits_processor`` are collected
as the walk visits them and handed to the batched processor in one call, before
their own processors, with views into the step's logits tensor.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm.executor.utils import RequestError
from tensorrt_llm.llmapi.llm import BaseLLM
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only

VOCAB = 8


class _Recorder:
    """Stands in for a BatchedLogitsProcessor: records each call and adds ``mark`` to every row."""

    def __init__(self, mark=1.0):
        self.calls = []
        self.mark = mark

    def __call__(self, req_ids, logits, token_ids, stream_ptr, client_ids):
        self.calls.append((req_ids, logits, token_ids, stream_ptr, client_ids))
        for rows in logits:
            rows += self.mark


def _request(
    req_id,
    *,
    batched=False,
    processors=None,
    beam_width=1,
    admitted_beam_width=None,
    tokens=(1, 2, 3),
    is_last_context_chunk=True,
    return_context_logits=False,
):
    tokens = list(tokens)
    return SimpleNamespace(
        is_last_context_chunk=is_last_context_chunk,
        py_return_context_logits=return_context_logits,
        context_chunk_size=len(tokens),
        py_request_id=req_id,
        py_client_id=100 + req_id,
        py_logits_post_processors=processors,
        py_apply_batched_logits_processor=batched,
        py_beam_width=admitted_beam_width or beam_width,
        py_prompt_len=len(tokens),
        py_orig_prompt_len=len(tokens),
        get_beam_width_by_iter=lambda for_next_iteration: beam_width,
        get_tokens=lambda beam: list(tokens),
    )


# The tests' logits are CPU tensors, so stand in for the CUDA stream the
# engine hands the callback.
_STREAM_PTR = 1234


@pytest.fixture(autouse=True)
def _cuda_stream(monkeypatch):
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device=None: SimpleNamespace(cuda_stream=_STREAM_PTR)
    )


def _engine(processor):
    engine = object.__new__(DecoderRunner)
    engine._mapping = SimpleNamespace(is_last_pp_rank=lambda: True, enable_attention_dp=False)
    engine._model = SimpleNamespace(lm_head=SimpleNamespace(num_embeddings=None))
    engine.batched_logits_processor = processor
    engine.start_beam_histories_callable = None
    return engine


def _scheduled(context=(), generation=()):
    return SimpleNamespace(
        context_requests=list(context),
        generation_requests=list(generation),
        all_requests=lambda: [*context, *generation],
    )


def _histories(paths, finished=None):
    # Stands in for PendingBeamHistories: each request's generated tokens per
    # beam, and which beams already finished.
    return SimpleNamespace(
        wait=lambda: paths,
        finished_beams=lambda: finished or [[False] * len(beams) for beams in paths],
    )


def _logits(rows):
    # Row r holds the value r everywhere, so edits are attributable to a row.
    return torch.arange(rows, dtype=torch.float32)[:, None].repeat(1, VOCAB)


def test_flagged_requests_share_one_call_in_scheduling_order():
    processor = _Recorder()
    # A middle prefill chunk is not sampled from, so it is not handed over;
    # get_tokens(0) is the whole prompt then, so only its chunk bookkeeping tells.
    middle_chunk = _request(4, batched=True, tokens=(1, 2, 3), is_last_context_chunk=False)
    context = _request(1, batched=True, tokens=(4, 5))
    plain = _request(2)
    generation = _request(3, batched=True, tokens=(6, 7, 8))
    logits = _logits(4)

    _engine(processor)._execute_logit_post_processors(
        _scheduled(context=[middle_chunk, context], generation=[plain, generation]),
        {"logits": logits},
    )

    assert len(processor.calls) == 1
    req_ids, rows, token_ids, stream_ptr, client_ids = processor.calls[0]
    assert req_ids == [1, 3]
    assert client_ids == [101, 103]
    assert token_ids == [[[4, 5]], [[6, 7, 8]]]
    assert [tuple(r.shape) for r in rows] == [(1, 1, VOCAB), (1, 1, VOCAB)]
    assert stream_ptr == _STREAM_PTR
    # The callback's in-place edits land in the step's logits, at each request's
    # own offset; the middle chunk's and the plain request's rows are untouched.
    assert torch.equal(logits[:, 0], torch.tensor([0.0, 2.0, 2.0, 4.0]))


def test_own_processors_run_after_the_batched_one_and_keep_the_last_word():
    # The LLM appends its own processors (thinking budget, Whisper's suppressed
    # tokens) to a request's list; they must see and may overwrite the batched edits.
    seen = []

    def own(req_id, rows, token_ids, stream_ptr, client_id):
        seen.append((req_id, rows[0, 0, 0].item()))
        rows.fill_(5.0)

    batched = _Recorder()
    flagged = _request(1, batched=True, processors=[own])
    plain = _request(2, processors=[own])
    logits = _logits(2)

    _engine(batched)._execute_logit_post_processors(
        _scheduled(generation=[flagged, plain]), {"logits": logits}
    )

    assert batched.calls[0][0] == [1]
    # The plain request's processor runs during the walk, before the batched call;
    # the flagged request's runs after it and sees its +1 (row 0 started at 0).
    assert seen == [(2, 1.0), (1, 1.0)]
    assert torch.equal(logits, torch.full((2, VOCAB), 5.0))


def test_beam_rows_and_histories_reach_the_batched_processor():
    processor = _Recorder()
    first = _request(1, batched=True, beam_width=2, admitted_beam_width=4, tokens=(1, 2))
    second = _request(2, batched=True, beam_width=1, admitted_beam_width=4, tokens=(3,))
    logits = _logits(8)
    histories = _histories([[[7], [8]]])

    _engine(processor)._execute_logit_post_processors(
        _scheduled(generation=[first, second]),
        {"logits": logits},
        pending_beam_histories=([first], histories),
    )

    req_ids, rows, token_ids, _, _ = processor.calls[0]
    assert req_ids == [1, 2]
    # Live beams only, and the prompt plus each beam's own hypothesis.
    assert [tuple(r.shape) for r in rows] == [(2, 1, VOCAB), (1, 1, VOCAB)]
    assert token_ids == [[[1, 2, 7], [1, 2, 8]], [[3]]]
    # The second request's rows start at the admission width, not the live one.
    assert torch.equal(logits[:, 0], torch.tensor([1.0, 2.0, 2.0, 3.0, 5.0, 5.0, 6.0, 7.0]))


@pytest.mark.parametrize("batched", [True, False], ids=["batched", "own"])
def test_finished_beams_are_left_out_and_the_live_ones_keep_their_rows(batched):
    # A disaggregated handoff whose first token on beam 0 is the end id: the
    # beam waits for its harvest, which discards its row this step.
    seen = []

    def ban_last_tokens(req_id, rows, token_ids, stream_ptr, client_id):
        seen.append([list(ids) for ids in token_ids])
        for ids in token_ids:
            rows[:, :, ids[-1]] = float("-inf")
        rows += 10.0

    def batched_ban(req_ids, logits, token_ids, stream_ptr, client_ids):
        for args in zip(req_ids, logits, token_ids):
            ban_last_tokens(*args, stream_ptr, None)

    processor = batched_ban if batched else None
    request = _request(
        1,
        batched=batched,
        processors=None if batched else [ban_last_tokens],
        beam_width=3,
        tokens=(5, 6),
    )
    logits = _logits(3)

    _engine(processor)._execute_logit_post_processors(
        _scheduled(generation=[request]),
        {"logits": logits},
        pending_beam_histories=(
            [request],
            _histories([[[2], [3], [4]]], finished=[[True, False, False]]),
        ),
    )

    # Only the live beams' histories, in beam order.
    assert seen == [[[5, 6, 3], [5, 6, 4]]]
    # The finished beam's row is untouched, and each live beam's edits reach its own row.
    assert torch.equal(logits[0], _logits(3)[0])
    for beam in (1, 2):
        assert torch.isinf(logits[beam, [3, 4]]).all()
        assert torch.equal(logits[beam, 5:], torch.full((VOCAB - 5,), beam + 10.0))
        # Token 2, the finished beam's last token, is not banned.
        assert logits[beam, 2] == beam + 10.0


def test_a_request_whose_beams_all_finished_reaches_no_processor():
    processor = _Recorder()
    request = _request(1, batched=True, beam_width=2)
    logits = _logits(2)

    _engine(processor)._execute_logit_post_processors(
        _scheduled(generation=[request]),
        {"logits": logits},
        pending_beam_histories=([request], _histories([[[2], [2]]], finished=[[True, True]])),
    )

    assert processor.calls == []
    assert torch.equal(logits, _logits(2))


@pytest.mark.parametrize("batched", [True, False], ids=["batched", "own"])
def test_a_remote_tail_source_reaches_no_processor(batched):
    # Its rows are placeholders: the generation worker samples the first real
    # token after replaying the tail, so an edit here could only end the
    # request before its handoff.
    processor = _Recorder()
    own = _Recorder()
    source = _request(
        1, batched=batched, processors=None if batched else [lambda *args: own.calls.append(args)]
    )
    source.py_csa2_remote_tail_mode = "source"
    logits = torch.zeros(1, VOCAB)

    _engine(processor)._execute_logit_post_processors(
        _scheduled(context=[source]), {"logits": logits}
    )

    assert processor.calls == []
    assert own.calls == []
    assert torch.equal(logits, torch.zeros(1, VOCAB))


def test_a_remote_tail_destination_keeps_its_processor():
    # The generation worker samples the request's first real token from the
    # last replayed row.
    processor = _Recorder()
    destination = _request(1, batched=True)
    destination.py_csa2_remote_tail_mode = "destination"
    generation = _request(2, batched=True)
    logits = _logits(2)

    _engine(processor)._execute_logit_post_processors(
        _scheduled(context=[destination], generation=[generation]), {"logits": logits}
    )

    assert processor.calls[0][0] == [1, 2]
    assert torch.equal(logits[:, 0], torch.tensor([1.0, 2.0]))


def test_a_prompt_with_context_logits_hands_over_its_last_row():
    # A prompt request that returns context logits keeps every row of its
    # chunk, and the token is sampled from the last of them.
    processor = _Recorder()
    prompt = _request(1, batched=True, tokens=(1, 2, 3), return_context_logits=True)
    generation = _request(2, batched=True, tokens=(4,))
    logits = _logits(4)

    _engine(processor)._execute_logit_post_processors(
        _scheduled(context=[prompt], generation=[generation]), {"logits": logits}
    )

    assert processor.calls[0][0] == [1, 2]
    assert torch.equal(logits[:, 0], torch.tensor([0.0, 1.0, 3.0, 4.0]))


def test_ragged_verification_is_refused_for_batched_only_requests():
    processor = _Recorder()
    request = _request(1, batched=True)
    request.py_verify_len = 2

    with pytest.raises(RuntimeError, match="DSpark ragged verification"):
        _engine(processor)._execute_logit_post_processors(
            _scheduled(generation=[request]), {"logits": _logits(4)}
        )

    assert processor.calls == []


def test_without_opted_in_requests_the_processor_is_not_called():
    processor = _Recorder()
    request = _request(1, processors=[lambda req_id, rows, tokens, stream_ptr, client_id: None])

    _engine(processor)._execute_logit_post_processors(
        _scheduled(generation=[request]), {"logits": _logits(1)}
    )

    assert processor.calls == []


def test_the_executor_refuses_the_flag_without_a_batched_processor():
    # LLM refuses it earlier; a request submitted to the executor directly fails
    # alone at admission instead of generating unprocessed.
    executor = object.__new__(PyExecutor)
    executor.llm_args = SimpleNamespace(batched_logits_processor=None, speculative_config=None)
    request = _request(1, batched=True)
    request.raise_if_validation_failed = lambda: None

    with pytest.raises(ValueError, match="batched_logits_processor"):
        executor._validate_request(request)


def test_the_executor_refuses_the_flag_under_speculative_decoding():
    # LLM refuses it earlier; under the drafter-based modes the walk would hand
    # the processor another request's draft rows.
    executor = object.__new__(PyExecutor)
    executor.llm_args = SimpleNamespace(
        batched_logits_processor=_Recorder(), speculative_config=object()
    )
    request = _request(1, batched=True)
    request.raise_if_validation_failed = lambda: None

    with pytest.raises(ValueError, match="speculative decoding"):
        executor._validate_request(request)


def test_the_walk_skips_flagged_requests_without_a_configured_processor():
    logits = _logits(1)

    _engine(None)._execute_logit_post_processors(
        _scheduled(generation=[_request(1, batched=True)]), {"logits": logits}
    )

    assert torch.equal(logits, _logits(1))


def test_beam_histories_start_for_batched_only_requests():
    started = []
    engine = _engine(_Recorder())
    engine.start_beam_histories_callable = lambda requests: started.append(requests) or "pending"
    beam = _request(1, batched=True, beam_width=2)
    single = _request(2, batched=True, beam_width=1)
    plain = _request(3, beam_width=2)
    own_single = _request(4, processors=[lambda *args: None], beam_width=1)

    result = engine._start_beam_histories(_scheduled(generation=[beam, single, plain, own_single]))

    assert result == ([beam], "pending")
    assert started == [[beam]]


def _llm(**args):
    defaults = dict(
        backend="pytorch",
        batched_logits_processor=None,
        enable_chunked_prefill=False,
        speculative_config=None,
    )
    return SimpleNamespace(
        args=SimpleNamespace(**{**defaults, **args}),
        _check_one_model_speculative_sampling=lambda params: None,
        _is_remote_engine_frontend=False,
    )


def test_the_flag_is_refused_without_a_batched_processor_on_the_llm():
    llm = _llm()
    params = SamplingParams(apply_batched_logits_processor=True)

    with pytest.raises(ValueError, match="batched_logits_processor"):
        BaseLLM._check_arguments(llm, 3, params, is_gen_only=True)

    llm.args.batched_logits_processor = _Recorder()
    BaseLLM._check_arguments(llm, 3, params, is_gen_only=True)


def test_the_flag_is_refused_with_speculative_decoding():
    """One-model workers sample before the walk; drafter modes sample rows the walk misaligns."""
    llm = _llm(batched_logits_processor=_Recorder(), speculative_config=object())
    params = SamplingParams(apply_batched_logits_processor=True)

    with pytest.raises(RequestError, match="speculative decoding"):
        BaseLLM._check_arguments(llm, 3, params, is_gen_only=True)

    # A request without the flag is unaffected, and so is the flag once
    # speculative decoding is off.
    BaseLLM._check_arguments(llm, 3, SamplingParams(), is_gen_only=True)
    llm.args.speculative_config = None
    BaseLLM._check_arguments(llm, 3, params, is_gen_only=True)
