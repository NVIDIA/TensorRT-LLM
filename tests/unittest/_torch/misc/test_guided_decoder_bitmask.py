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
import math
from types import SimpleNamespace
from typing import List

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import guided_decoder as guided_decoder_module
from tensorrt_llm._torch.pyexecutor.guided_decoder import (
    CapturableGuidedDecoder,
    GuidedDecoder,
    GuidedRequest,
    GuidedRequests,
    row_has_valid_token,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import _UNBOUNDED_PAUSE_MAX_INPUT_LEN
from tensorrt_llm.llmapi.llm_args import GuidedDecodingConfig


def _empty_row(vocab_size_padded: int) -> torch.Tensor:
    return torch.zeros(math.ceil(vocab_size_padded / 32), dtype=torch.int32)


# 128000 is word-aligned; 128001 and 128031 leave a partial last word.
@pytest.mark.parametrize("vocab_size_padded", [128000, 128001, 128031])
def test_dead_end_row_has_no_valid_token(vocab_size_padded: int):
    """A grammar state with no valid continuation must be reported as dead."""
    assert not row_has_valid_token(_empty_row(vocab_size_padded), vocab_size_padded)


@pytest.mark.parametrize("vocab_size_padded", [128000, 128001, 128031])
@pytest.mark.parametrize("token_id_from_end", [0, 1, 32, 12345])
def test_single_valid_token_is_detected(vocab_size_padded: int, token_id_from_end: int):
    """A single set bit anywhere below vocab_size_padded keeps the row alive."""
    token_id = vocab_size_padded - 1 - token_id_from_end
    row = _empty_row(vocab_size_padded)
    row[token_id // 32] |= 1 << (token_id % 32)
    assert row_has_valid_token(row, vocab_size_padded)


@pytest.mark.parametrize("vocab_size_padded", [128001, 128031])
def test_trailing_padding_bits_do_not_count(vocab_size_padded: int):
    """Padding bits above vocab_size_padded must not mark a dead row valid.

    The apply kernel never reads them and the backends do not guarantee they
    are cleared, so counting them would let a fully masked row reach the
    sampler and produce a NaN logits row.
    """
    row = _empty_row(vocab_size_padded)
    num_words, num_tail_bits = divmod(vocab_size_padded, 32)
    # Set every bit of the last word that lies at or above vocab_size_padded.
    row[num_words] = torch.tensor(-1 << num_tail_bits, dtype=torch.int32)
    assert not row_has_valid_token(row, vocab_size_padded)

    # The highest in-range bit of that same partial word must still count.
    row[num_words] |= 1 << (num_tail_bits - 1)
    assert row_has_valid_token(row, vocab_size_padded)


def test_sign_bit_counts_as_valid_token():
    """Bit 31 of a word makes the int32 negative; it is still a valid token."""
    vocab_size_padded = 128000
    row = _empty_row(vocab_size_padded)
    row[0] = torch.tensor(-2147483648, dtype=torch.int32)  # only bit 31 set
    assert row_has_valid_token(row, vocab_size_padded)


# --- _build dead-end handling -------------------------------------------------

_VOCAB_SIZE = 128000
_SLOT = 0
# Any non-None value works: the tests pre-seed the matcher, so the grammar
# matcher factory is never asked to compile these params.
_GUIDED_PARAMS = object()


class _ScriptedMatcher:
    """Grammar matcher whose per-position bitmask rows are scripted by the test.

    `rows[i]` says whether the i-th `fill_next_token_bitmask` call should
    produce a row with a valid token; a False entry is a dead-end state. Calls
    past the end of the script produce a valid row, so that a regression which
    fails to stop at a dead end is caught by an assertion rather than by this
    helper running out of scripted rows.
    """

    def __init__(self, rows: List[bool]):
        self._rows = rows
        self.accepted: List[int] = []
        self.num_rolled_back = 0
        self._num_fills = 0

    def accept_token(self, token_id: int) -> bool:
        self.accepted.append(token_id)
        return True

    def rollback(self, num_tokens: int) -> None:
        self.num_rolled_back += num_tokens
        del self.accepted[len(self.accepted) - num_tokens :]

    def fill_next_token_bitmask(self, bitmask: torch.Tensor, index: int) -> None:
        has_valid_token = self._rows[self._num_fills] if self._num_fills < len(self._rows) else True
        self._num_fills += 1
        bitmask[index].zero_()
        if has_valid_token:
            bitmask[index][0] = 1

    def is_terminated(self) -> bool:
        return False


def _make_decoder(monkeypatch, max_num_draft_tokens: int) -> GuidedDecoder:
    # The factory needs a real tokenizer and a compiled grammar; stub it out so
    # __init__ runs unchanged while the tests drive a scripted matcher instead.
    monkeypatch.setattr(
        guided_decoder_module, "XGrammarMatcherFactory", lambda *args, **kwargs: None
    )
    return GuidedDecoder(
        GuidedDecodingConfig(),
        max_num_sequences=4,
        vocab_size_padded=_VOCAB_SIZE,
        max_num_draft_tokens=max_num_draft_tokens,
    )


def _generation_request(
    *,
    is_draft: bool,
    draft_tokens: List[int],
    request_id: int = 7,
    seq_slot: int = _SLOT,
) -> GuidedRequest:
    return GuidedRequest(
        guided_decoding_params=_GUIDED_PARAMS,
        request_id=request_id,
        seq_slot=seq_slot,
        is_generation_in_progress_state=True,
        new_token=11,
        is_draft=is_draft,
        draft_tokens=draft_tokens,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_build_fails_request_on_dead_end_row(monkeypatch):
    """A dead end fails that one request instead of reaching the sampler."""
    decoder = _make_decoder(monkeypatch, max_num_draft_tokens=0)
    decoder.grammar_matchers[_SLOT] = _ScriptedMatcher([False])
    requests = GuidedRequests(
        [_generation_request(is_draft=False, draft_tokens=[])],
        num_contexts=0,
        num_generations=1,
        max_num_draft_tokens=0,
    )

    failed_requests = decoder._build(requests)

    assert [req_id for req_id, _ in failed_requests] == [7]
    # The row must stay unguided so the apply kernel skips it entirely.
    assert decoder.token_mask_host[0].item() == 0
    # Cleared so the failed request is skipped by _rollback_rejected_tokens,
    # which would otherwise raise on a negative rollback count.
    assert decoder.num_advanced_tokens[_SLOT] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_build_draft_dead_end_is_rolled_back(monkeypatch):
    """A draft dead end terminates drafting and stays rollback-accurate."""
    decoder = _make_decoder(monkeypatch, max_num_draft_tokens=4)
    matcher = _ScriptedMatcher([False])
    decoder.grammar_matchers[_SLOT] = matcher
    requests = GuidedRequests(
        [_generation_request(is_draft=True, draft_tokens=[])],
        num_contexts=0,
        num_generations=1,
        max_num_draft_tokens=4,
    )

    failed_requests = decoder._build(requests)

    assert failed_requests == []
    assert decoder.is_draft_terminated[_SLOT]
    assert decoder.token_mask_host[0].item() == 0
    # The matcher accepted new_token before hitting the dead end, so the
    # drafting loop must roll that advance back; otherwise the target model
    # resumes from a matcher that is one token ahead.
    assert decoder.num_advanced_draft_tokens[_SLOT] == 1
    decoder._rollback_draft_tokens(requests)
    assert matcher.num_rolled_back == 1
    assert matcher.accepted == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_build_draft_position_dead_end_stops_guiding(monkeypatch):
    """A dead end at a draft position leaves later positions unguided."""
    decoder = _make_decoder(monkeypatch, max_num_draft_tokens=2)
    decoder.grammar_matchers[_SLOT] = _ScriptedMatcher([True, False])
    requests = GuidedRequests(
        [_generation_request(is_draft=False, draft_tokens=[21, 22])],
        num_contexts=0,
        num_generations=1,
        max_num_draft_tokens=2,
    )

    failed_requests = decoder._build(requests)

    # The request itself is still viable: only drafting stops early.
    assert failed_requests == []
    assert decoder.token_mask_host[0].item() == 1
    assert decoder.token_mask_host[1].item() == 0
    assert decoder.token_mask_host[2].item() == 0
    assert decoder.num_guided_tokens[_SLOT] == 1
    # new_token plus the one accepted draft token.
    assert decoder.num_advanced_tokens[_SLOT] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_build_dead_end_isolates_the_failing_request(monkeypatch):
    """Only the dead-end request fails; the rest of the batch keeps decoding.

    This is the property the fix exists for: before it, a single dead-end row
    took down the whole deployment via the sampler's global NaN assert.
    """
    decoder = _make_decoder(monkeypatch, max_num_draft_tokens=0)
    decoder.grammar_matchers[0] = _ScriptedMatcher([False])
    decoder.grammar_matchers[1] = _ScriptedMatcher([True])
    requests = GuidedRequests(
        [
            _generation_request(is_draft=False, draft_tokens=[], request_id=7, seq_slot=0),
            _generation_request(is_draft=False, draft_tokens=[], request_id=8, seq_slot=1),
        ],
        num_contexts=0,
        num_generations=2,
        max_num_draft_tokens=0,
    )

    failed_requests = decoder._build(requests)

    assert [req_id for req_id, _ in failed_requests] == [7]
    # The healthy request keeps its guided row and stays constrained.
    assert decoder.token_mask_host[0].item() == 0
    assert decoder.token_mask_host[1].item() == 1
    assert decoder.num_guided_tokens[1] == 1
    assert decoder.num_advanced_tokens[1] == 1


# --- disagg generation matcher initialization --------------------------------

_INVALID_PARAMS = object()


class _MatcherFactory:
    """Creates scripted matchers and rejects `_INVALID_PARAMS` like a compile error."""

    def create(self, guided_decoding_params):
        if guided_decoding_params is _INVALID_PARAMS:
            raise ValueError("matcher compile error")
        return _ScriptedMatcher([True])


def _disagg_generation_request(guided_decoding_params, request_id: int, seq_slot: int):
    request = _generation_request(
        is_draft=False, draft_tokens=[], request_id=request_id, seq_slot=seq_slot
    )
    request.guided_decoding_params = guided_decoding_params
    request.is_generation_only_first_iteration = True
    return request


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_disagg_init_failure_fails_only_that_request(monkeypatch):
    """A matcher that cannot be created fails its request at the next build.

    The other request of the batch gets its matcher and stays guided.
    """
    decoder = _make_decoder(monkeypatch, max_num_draft_tokens=0)
    decoder.grammar_matcher_factory = _MatcherFactory()
    # A matcher left in the slot by an earlier request must not be reused.
    decoder.grammar_matchers[0] = _ScriptedMatcher([True])
    requests = GuidedRequests(
        [
            _disagg_generation_request(_INVALID_PARAMS, request_id=7, seq_slot=0),
            _disagg_generation_request(_GUIDED_PARAMS, request_id=8, seq_slot=1),
        ],
        num_contexts=0,
        num_generations=2,
        max_num_draft_tokens=0,
    )

    decoder._init_disagg_gen_requests(requests)

    assert decoder.grammar_matchers[0] is None
    assert decoder.grammar_matchers[1] is not None

    failed_requests = decoder._build(requests)

    assert [req_id for req_id, _ in failed_requests] == [7]
    assert "matcher compile error" in failed_requests[0][1]
    assert decoder.token_mask_host[0].item() == 0
    assert decoder.token_mask_host[1].item() == 1
    # Reported once: the following build has nothing left to report.
    assert decoder._build(requests) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_disagg_init_failure_is_skipped_by_rollback(monkeypatch):
    """Rollback passes after a failed matcher creation do not touch the slot."""
    decoder = _make_decoder(monkeypatch, max_num_draft_tokens=2)
    decoder.grammar_matcher_factory = _MatcherFactory()
    decoder.num_advanced_tokens[0] = 3
    decoder.num_advanced_draft_tokens[0] = 2
    requests = GuidedRequests(
        [_disagg_generation_request(_INVALID_PARAMS, request_id=7, seq_slot=0)],
        num_contexts=0,
        num_generations=1,
        max_num_draft_tokens=2,
    )

    decoder._init_disagg_gen_requests(requests)
    decoder._rollback_rejected_tokens(requests)
    decoder._rollback_draft_tokens(requests)

    assert decoder.grammar_matchers[0] is None


# --- capturable decoder: failures travel through the host functions ------------


def _make_capturable_decoder(monkeypatch, max_num_draft_tokens: int) -> CapturableGuidedDecoder:
    monkeypatch.setattr(
        guided_decoder_module, "XGrammarMatcherFactory", lambda *args, **kwargs: None
    )
    # The constructor forces the eager torch.compile stance process-wide; keep
    # the test process unchanged.
    monkeypatch.setattr(torch.compiler, "set_stance", lambda *args, **kwargs: None)
    return CapturableGuidedDecoder(
        GuidedDecodingConfig(),
        max_num_sequences=4,
        vocab_size_padded=_VOCAB_SIZE,
        max_num_draft_tokens=max_num_draft_tokens,
    )


def _run_capturable_step(
    decoder: CapturableGuidedDecoder, requests: GuidedRequests
) -> torch.Tensor:
    """Hand `requests` to the host functions like add_batch does and run one target step."""
    decoder.requests = requests
    decoder.active = True
    decoder._hand_over_batch(has_new_tokens=False)
    logits = torch.zeros(requests.num_bitmask_tokens, _VOCAB_SIZE, device="cuda")
    decoder.execute(logits)
    torch.cuda.synchronize()
    return logits


# The CUDA driver runs the host functions on a thread of its own, which the
# threading module registers as a dummy thread and the leak check would report.
_runs_host_functions = pytest.mark.threadleak(enabled=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@_runs_host_functions
def test_capturable_disagg_init_failure_reaches_the_host(monkeypatch):
    """The build host function hands the failed request back, tagged with its batch.

    `build` runs as a CUDA host function whose return value is lost, so the
    failure comes back through `take_failed_requests`, which releases it only
    once the executor reports that batch as complete. The other request of
    the batch gets its matcher and its logits row is masked, and a healthy
    request scheduled into the failed slot afterwards is guided as usual.
    """
    decoder = _make_capturable_decoder(monkeypatch, max_num_draft_tokens=0)
    decoder.grammar_matcher_factory = _MatcherFactory()
    requests = GuidedRequests(
        [
            _disagg_generation_request(_INVALID_PARAMS, request_id=7, seq_slot=0),
            _disagg_generation_request(_GUIDED_PARAMS, request_id=8, seq_slot=1),
        ],
        num_contexts=0,
        num_generations=2,
        max_num_draft_tokens=0,
    )

    logits = _run_capturable_step(decoder, requests)

    batch_id = decoder.last_added_batch_id
    assert batch_id == 1
    # Not released before the executor has synchronized on this batch.
    assert decoder.take_failed_requests(batch_id - 1) == []
    failed_requests = decoder.take_failed_requests(batch_id)
    assert [req_id for req_id, _ in failed_requests] == [7]
    assert "matcher compile error" in failed_requests[0][1]
    assert decoder.grammar_matchers[0] is None
    assert decoder.grammar_matchers[1] is not None
    # Request 7 stays unguided; request 8 only allows the scripted token 0.
    assert torch.all(logits[0] == 0)
    assert logits[1, 0] == 0
    assert torch.all(logits[1, 1:] < -1e30)
    # Reported once.
    assert decoder.take_failed_requests(batch_id) == []

    # The next batch reuses the failed slot for a healthy request while
    # request 8 continues: both rows are masked and nothing is reported.
    next_requests = GuidedRequests(
        [
            _disagg_generation_request(_GUIDED_PARAMS, request_id=9, seq_slot=0),
            _generation_request(is_draft=False, draft_tokens=[], request_id=8, seq_slot=1),
        ],
        num_contexts=0,
        num_generations=2,
        max_num_draft_tokens=0,
    )
    next_logits = _run_capturable_step(decoder, next_requests)

    assert decoder.take_failed_requests(decoder.last_added_batch_id) == []
    assert decoder.grammar_matchers[0] is not None
    assert torch.all(next_logits[:, 0] == 0)
    assert torch.all(next_logits[:, 1:] < -1e30)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@_runs_host_functions
def test_capturable_failures_are_released_per_batch(monkeypatch):
    """A later batch's failure stays queued until that batch is reported complete."""
    decoder = _make_capturable_decoder(monkeypatch, max_num_draft_tokens=0)
    decoder.grammar_matcher_factory = _MatcherFactory()
    first = GuidedRequests(
        [_disagg_generation_request(_INVALID_PARAMS, request_id=7, seq_slot=0)],
        num_contexts=0,
        num_generations=1,
        max_num_draft_tokens=0,
    )
    second = GuidedRequests(
        [_disagg_generation_request(_INVALID_PARAMS, request_id=9, seq_slot=1)],
        num_contexts=0,
        num_generations=1,
        max_num_draft_tokens=0,
    )

    _run_capturable_step(decoder, first)
    _run_capturable_step(decoder, second)

    assert decoder.last_added_batch_id == 2
    assert [req_id for req_id, _ in decoder.take_failed_requests(1)] == [7]
    assert decoder.take_failed_requests(1) == []
    assert [req_id for req_id, _ in decoder.take_failed_requests(2)] == [9]
    assert decoder.take_failed_requests(2) == []


# --- recompute ----------------------------------------------------------------


def _build_recomputed_request(monkeypatch, matcher):
    """Build the last context chunk of a guided request after a recompute."""
    request = LlmRequest(
        request_id=7,
        max_new_tokens=8,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    request.py_guided_decoding_params = _GUIDED_PARAMS
    for token in (10, 11):
        request.add_new_token(token, 0)
    # Pause the request with the input-length cap that PyExecutor uses for a recompute.
    request.reset_for_recompute(_UNBOUNDED_PAUSE_MAX_INPUT_LEN)
    # Prefill the whole replayed prompt in one chunk, so this is the last context chunk.
    request.context_chunk_size = request.context_remaining_length
    request.py_seq_slot = _SLOT

    decoder = _make_decoder(monkeypatch, max_num_draft_tokens=0)
    decoder.grammar_matcher_factory = SimpleNamespace(create=lambda params: matcher)
    requests = GuidedRequests(
        [GuidedRequest.from_llm_request(request)],
        num_contexts=1,
        num_generations=0,
        max_num_draft_tokens=0,
    )
    return decoder, decoder._build(requests)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("accepts", [True, False], ids=["accepted", "rejected"])
def test_recompute_replays_generated_tokens_into_matcher(monkeypatch, accepts):
    """A recomputed guided request replays its generated tokens, and a rejected one fails it."""
    matcher = _ScriptedMatcher([True])
    if not accepts:
        matcher.accept_token = lambda token_id: False

    decoder, failed_requests = _build_recomputed_request(monkeypatch, matcher)

    if accepts:
        assert failed_requests == []
        assert decoder.grammar_matchers[_SLOT] is matcher
        assert matcher.accepted == [10, 11]
    else:
        assert [req_id for req_id, _ in failed_requests] == [7]
        assert "rejected token 10" in failed_requests[0][1]
    # Only a request that is not failed gets a next-token mask.
    assert decoder.token_mask_host[0].item() == int(accepts)


class _TerminatingMatcher(_ScriptedMatcher):
    """Matcher that terminates once it accepts EOS and rejects every token after it."""

    def __init__(self, eos_token: int):
        super().__init__([True])
        self._eos_token = eos_token

    def accept_token(self, token_id: int) -> bool:
        if self.is_terminated():
            return False
        return super().accept_token(token_id)

    def is_terminated(self) -> bool:
        return self._eos_token in self.accepted


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_recompute_replay_stops_at_terminated_matcher(monkeypatch):
    """A request that generated past EOS (ignore_eos) replays only up to EOS."""
    matcher = _TerminatingMatcher(eos_token=10)

    decoder, failed_requests = _build_recomputed_request(monkeypatch, matcher)

    assert failed_requests == []
    assert decoder.grammar_matchers[_SLOT] is matcher
    assert matcher.accepted == [10]
    # A terminated matcher guides no further token.
    assert decoder.token_mask_host[0].item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_recompute_chunked_and_second_recompute_replay_exact_tokens(monkeypatch):
    """Chunked replay and a second recompute replay all generated tokens, and non-recompute replays none."""
    # Never-recomputed request: orig_prompt_len == prompt_len, so no tokens are replayed.
    fresh = LlmRequest(
        request_id=8,
        max_new_tokens=8,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    fresh.py_guided_decoding_params = _GUIDED_PARAMS
    fresh.context_chunk_size = fresh.context_remaining_length
    fresh.py_seq_slot = _SLOT
    fresh_matcher = _ScriptedMatcher([True])
    decoder = _make_decoder(monkeypatch, max_num_draft_tokens=0)
    decoder.grammar_matcher_factory = SimpleNamespace(create=lambda params: fresh_matcher)
    assert (
        decoder._build(
            GuidedRequests(
                [GuidedRequest.from_llm_request(fresh)],
                num_contexts=1,
                num_generations=0,
                max_num_draft_tokens=0,
            )
        )
        == []
    )
    assert fresh_matcher.accepted == []

    # Chunked replay after first recompute, followed by another generated token and second recompute.
    request = LlmRequest(
        request_id=9,
        max_new_tokens=8,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    request.py_guided_decoding_params = _GUIDED_PARAMS
    for token in (10, 11):
        request.add_new_token(token, 0)
    request.reset_for_recompute(_UNBOUNDED_PAUSE_MAX_INPUT_LEN)
    # Non-final context chunk does not initialize or replay the matcher yet.
    request.context_chunk_size = 2
    request.py_seq_slot = _SLOT
    first_matcher = _ScriptedMatcher([True])
    decoder = _make_decoder(monkeypatch, max_num_draft_tokens=0)
    decoder.grammar_matcher_factory = SimpleNamespace(create=lambda params: first_matcher)
    assert (
        decoder._build(
            GuidedRequests(
                [GuidedRequest.from_llm_request(request)],
                num_contexts=1,
                num_generations=0,
                max_num_draft_tokens=0,
            )
        )
        == []
    )
    assert first_matcher.accepted == []
    # Advance to the final context chunk; replay restores [10, 11].
    request.move_to_next_context_chunk()
    request.context_chunk_size = request.context_remaining_length
    assert (
        decoder._build(
            GuidedRequests(
                [GuidedRequest.from_llm_request(request)],
                num_contexts=1,
                num_generations=0,
                max_num_draft_tokens=0,
            )
        )
        == []
    )
    assert first_matcher.accepted == [10, 11]

    # Generate one more token and recompute a second time; orig_prompt_len stays 3.
    request.move_to_next_context_chunk()
    request.add_new_token(12, 0)
    request.reset_for_recompute(_UNBOUNDED_PAUSE_MAX_INPUT_LEN)
    request.context_chunk_size = request.context_remaining_length
    request.py_seq_slot = _SLOT
    second_matcher = _ScriptedMatcher([True])
    decoder.grammar_matcher_factory = SimpleNamespace(create=lambda params: second_matcher)
    assert (
        decoder._build(
            GuidedRequests(
                [GuidedRequest.from_llm_request(request)],
                num_contexts=1,
                num_generations=0,
                max_num_draft_tokens=0,
            )
        )
        == []
    )
    assert second_matcher.accepted == [10, 11, 12]
