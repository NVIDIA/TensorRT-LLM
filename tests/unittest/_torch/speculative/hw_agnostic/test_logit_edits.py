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
"""Embedding bias and bad words of one-model speculative decoding.

The per-slot tables and their device passes are plain torch, so they run on the CPU.
The last test decodes with speculation through the worker's logits-edit pass and compares
the result with a sequential decode that applies the same edits one token at a time.
"""

import types
from typing import Callable, Optional

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.sampler import penalties as penalty_ops
from tensorrt_llm._torch.speculative import logit_edits
from tensorrt_llm._torch.speculative.interface import OneModelSamplingParams, SpecWorkerBase
from tensorrt_llm._torch.speculative.logit_edits import LogitEditState
from tensorrt_llm._torch.speculative.mtp import MTPWorker
from tensorrt_llm.bindings import SamplingConfig
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only

VOCAB = 12
SLOTS = 4


class _Request:
    """The request fields ``LogitEditState.observe`` reads."""

    def __init__(
        self,
        slot: Optional[int],
        tokens: list[int],
        *,
        bias: Optional[torch.Tensor | tuple[tuple[int, float], ...]] = None,
        bad_words: Optional[list[list[int]]] = None,
        last_chunk: bool = True,
        temperature: Optional[float] = None,
    ):
        self.py_seq_slot = slot
        if temperature is not None:
            # Normalized as OneModelSamplingParams caches it.
            self.py_spec_sampling_params = types.SimpleNamespace(temperature=temperature)
        self.py_embedding_bias = bias
        self.py_bad_words = bad_words
        self.is_context_init_state = True
        self.is_last_context_chunk = last_chunk
        self.tokens = list(tokens)

    def get_num_tokens(self, beam_idx: int) -> int:
        return len(self.tokens)

    def get_tokens_range(self, beam_idx: int, begin: int, end: int) -> list[int]:
        return self.tokens[max(begin, 0) : end]


class _StubSpecWorker(SpecWorkerBase):
    """Concrete ``SpecWorkerBase`` that stubs out the abstract API."""

    @property
    def max_draft_len(self) -> int:
        return 8

    def _forward_impl(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError


def _make_worker() -> _StubSpecWorker:
    worker = _StubSpecWorker.__new__(_StubSpecWorker)
    torch.nn.Module.__init__(worker)
    return worker


def _state() -> LogitEditState:
    return LogitEditState.create(slot_capacity=SLOTS, vocab_size=VOCAB, device="cpu")


def _bias(entries: dict[int, float], size: int = VOCAB) -> torch.Tensor:
    bias = torch.zeros(size)
    for token, value in entries.items():
        bias[token] = value
    return bias


def _sparse(entries: dict[int, float]) -> tuple[tuple[int, float], ...]:
    """The sparse form LlmRequest.py_embedding_bias holds on the executor."""
    return tuple(sorted(entries.items()))


def _dense_half(entries: dict[int, float]) -> torch.Tensor:
    """A dense bias as a float16 tensor, a dtype a caller may hand over."""
    return _bias(entries).half()


def _no_drafts(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.zeros((rows, 0), dtype=torch.int64),
        torch.zeros((rows, 0), dtype=torch.bool),
    )


def _banned(logits: torch.Tensor) -> list[list[int]]:
    return [torch.nonzero(torch.isneginf(row)).reshape(-1).tolist() for row in logits]


@pytest.mark.parametrize(
    "form", [_bias, _dense_half, _sparse], ids=["dense", "dense_half", "sparse"]
)
def test_embedding_bias_is_added_to_the_rows_of_its_slot(
    form: Callable[[dict[int, float]], torch.Tensor | tuple[tuple[int, float], ...]],
) -> None:
    state = _state()
    entries = {0: 1.5, 5: -2.0, VOCAB - 1: 4.0}
    bias = _bias(entries)
    state.observe([_Request(2, [1], bias=form(entries)), _Request(0, [1])])

    logits = torch.arange(4 * VOCAB, dtype=torch.float32).reshape(4, VOCAB)
    expected = logits.clone()
    expected[0] += bias
    expected[2] += bias
    # Rows of slot 2, of slot 0 (no bias) and of a padding request.
    row_slots = torch.tensor([2, 0, 2, state.dummy_row])
    logit_edits.apply_embedding_bias(logits, state, row_slots)

    assert torch.equal(logits, expected)


@pytest.mark.parametrize(
    "bias, outside",
    [
        (_bias({3: 1.0, VOCAB + 2: 9.0}, size=VOCAB + 4), True),
        # Negative and past-vocabulary ids drop out.
        (((3, 1.0), (-1, 2.0), (VOCAB + 2, 9.0)), True),
        # A repeated token keeps its last value; zero entries drop out.
        (((3, 0.5), (4, 0.0), (5, 2.0), (3, 1.0), (5, 0.0)), False),
    ],
    ids=["dense_outside", "sparse_outside", "sparse_repeated"],
)
def test_embedding_bias_keeps_the_entries_that_address_the_vocabulary(
    bias: torch.Tensor | tuple[tuple[int, float], ...],
    outside: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = []
    monkeypatch.setattr(
        logit_edits.logger, "warning_once", lambda message, key: warnings.append(key)
    )
    state = _state()
    state.observe([_Request(1, [1], bias=bias)])

    logits = torch.zeros((1, VOCAB))
    logit_edits.apply_embedding_bias(logits, state, torch.tensor([1]))

    assert logits[0].tolist() == _bias({3: 1.0}).tolist()
    assert warnings == (["spec_embedding_bias_past_vocab"] if outside else [])


_FLOAT32_MAX = torch.finfo(torch.float32).max


@pytest.mark.parametrize("temperature", [1e-20, 1e-5, 0.5, 1.0])
@pytest.mark.parametrize(
    "entries, expected",
    [
        # A forced and a banned token.
        ({3: _FLOAT32_MAX, 7: -_FLOAT32_MAX}, [3]),
        # Two forced tokens keep their order, down to adjacent float32 values.
        ({3: _FLOAT32_MAX, 7: _FLOAT32_MAX / 2}, [3]),
        ({3: 1.0000000150474662e30, 7: 1.00000009060533e30}, [7]),
        # Every token banned: the row stays finite and uniform.
        ({token: -_FLOAT32_MAX for token in range(VOCAB)}, list(range(VOCAB))),
    ],
    ids=["force_and_ban", "float32_max_over_half", "adjacent", "all_banned"],
)
def test_worker_edits_stay_finite_and_ordered_after_temperature_scaling(
    entries: dict[int, float],
    expected: list[int],
    temperature: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Admission accepts any finite float32 bias; the samplers divide the edited logits by the
    # temperature before normalizing. No request here has an occurrence penalty.
    monkeypatch.setattr(penalty_ops, "apply_penalties", lambda *args: None)
    state = _state()
    state.observe([_Request(1, [1], bias=_sparse(entries))])

    edited = _make_worker()._edit_target_logits(
        torch.zeros((1, VOCAB)),
        torch.empty((0, 2), dtype=torch.int32),
        num_contexts=1,
        batch_size=1,
        spec_metadata=_spec_metadata(state, [1]),
    )
    probs = torch.softmax(edited / temperature, dim=-1)[0]

    reference = torch.zeros(VOCAB)
    reference[expected] = 1.0 / len(expected)
    torch.testing.assert_close(probs, reference)


# Rows per request (slots 1, 2, 3): three context requests, or a context request and two
# generation requests verifying uniform or ragged (packed ``verify_lens``) rows.
_LAYOUTS = {"context": (1, 1, 1), "uniform": (1, 2, 2), "ragged": (1, 1, 3)}


@pytest.mark.parametrize("layout", list(_LAYOUTS))
@pytest.mark.parametrize(
    "temperatures",
    [
        (3e38, 1e-20, 0.5),
        (1e-20, 3e38, 1e-5),
        (0.5, 2.0, 1e-20),
        (2.0, 1.0, 2.0),
        (1.0, 0.5, 1.0),
    ],
)
def test_worker_edits_keep_each_rows_softmax_at_its_temperature(
    temperatures: tuple[float, float, float], layout: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(penalty_ops, "apply_penalties", lambda *args: None)
    state = _state()
    slots = (1, 2, 3)
    # A sibling in slot 0 bans every token, so its row has no finite maximum to shift by. It
    # samples below 1, as the forced rows its state must not stop from shifting do.
    banned = _Request(0, [1], bad_words=[[token] for token in range(VOCAB)], temperature=0.5)
    # The slots' previous occupants sampled on the other side of 1.
    state.observe(
        [_Request(0, [1], temperature=2.0)]
        + [
            _Request(slot, [1], temperature=0.5 if temperature >= 1.0 else 2.0)
            for slot, temperature in zip(slots, temperatures)
        ]
    )
    # Two requests each with a forced and a banned token, and one with a small bias.
    entries = [{3: _FLOAT32_MAX, 7: -_FLOAT32_MAX}, {4: _FLOAT32_MAX, 8: -_FLOAT32_MAX}, {5: 2.0}]
    state.observe(
        [banned]
        + [
            _Request(slot, [1], bias=_sparse(row), temperature=temperature)
            for slot, row, temperature in zip(slots, entries, temperatures)
        ]
    )
    # The banned sibling is a context request, first in the batch.
    counts = torch.tensor((1, *_LAYOUTS[layout]))
    rows = int(counts.sum())
    metadata = _spec_metadata(state, [0, *slots])
    if layout == "context":
        num_contexts, draft_tokens = 4, torch.empty((0, 2), dtype=torch.int32)
    else:
        num_contexts = 2
        draft_tokens = torch.zeros((2, int(counts[2:].max()) - 1), dtype=torch.int32)
    if layout == "ragged":
        metadata.is_ragged_verify = True
        metadata.verify_lens = counts[2:]
        metadata.qo_indptr = torch.tensor([0, int(counts[2]), int(counts[2:].sum())])
    logits = torch.linspace(-1.0, 1.0, rows * VOCAB).reshape(rows, VOCAB)
    column = torch.tensor((0.5, *temperatures)).repeat_interleave(counts).reshape(-1, 1)

    edited = _make_worker()._edit_target_logits(
        logits,
        draft_tokens,
        num_contexts=num_contexts,
        batch_size=4,
        spec_metadata=metadata,
    )
    assert torch.isneginf(edited[0]).all()
    probs = torch.softmax(edited[1:] / column[1:], dim=-1)

    bias = torch.stack([_bias(row).double() for row in entries]).repeat_interleave(
        counts[1:], dim=0
    )
    reference = torch.softmax((logits[1:].double() + bias) / column[1:].double(), dim=-1).float()
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs, reference)


@pytest.mark.parametrize(
    "sampling, shift",
    [
        ({}, True),
        ({"temperature": 0.0}, True),
        ({"temperature": 0.5}, True),
        ({"temperature": 1.0}, False),
        ({"temperature": 2.0, "top_k": 5}, False),
        # Greedy whatever the temperature.
        ({"temperature": 2.0, "top_k": 1}, True),
    ],
    ids=["default_greedy", "zero", "below_one", "one", "above_one_top_k", "above_one_top_k_1"],
)
def test_slot_shift_follows_the_normalized_temperature(sampling: dict, shift: bool) -> None:
    request = LlmRequest(
        request_id=1,
        max_new_tokens=4,
        input_tokens=[1, 2],
        sampling_config=SamplingConfig(SamplingParams(**sampling)._get_sampling_config()),
        is_streaming=False,
    )
    request.py_seq_slot = 2
    request.context_chunk_size = request.prompt_len
    # Cached on the request when the step's sampling parameters are gathered, before observe.
    OneModelSamplingParams.of_request(request)
    state = _state()

    state.observe([request])

    assert state.shift_rows[:, 0].tolist() == [True, True, shift, True, True]


def test_slot_shifts_are_uploaded_only_when_a_slot_changes_occupant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _state()
    copy = device_copy.copy
    sites = []

    def recording_copy(site: CopySite, *args: object, **kwargs: object) -> bool:
        sites.append(site)
        return copy(site, *args, **kwargs)

    monkeypatch.setattr(device_copy, "copy", recording_copy)
    # Through a copier, as the executor runs it: the site's declared direction is checked.
    with device_copy.active(DeviceCopier(CopyPlan(), torch.device("cpu"))):
        request = _Request(1, [1], temperature=2.0)
        state.observe([])
        assert sites == []
        state.observe([request])
        assert sites == [CopySite.SPEC_LOGIT_SHIFT_ROWS]
        # The same occupant, sampling.
        request.is_context_init_state = False
        state.observe([request])
        assert sites == [CopySite.SPEC_LOGIT_SHIFT_ROWS]
        # A new occupant, even on the same side of 1; several in one step share one copy.
        state.observe([_Request(1, [1], temperature=3.0)])
        assert sites == [CopySite.SPEC_LOGIT_SHIFT_ROWS] * 2
        state.observe([_Request(2, [1], temperature=2.0), _Request(3, [1], temperature=0.5)])
        assert sites == [CopySite.SPEC_LOGIT_SHIFT_ROWS] * 3
        assert state.shift_rows[:, 0].tolist() == [True, False, False, True, True]


def test_slot_shifts_are_uploaded_again_after_a_failed_or_dropped_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _state()
    copy = device_copy.copy
    dropped = []

    def failing_copy(*args: object, **kwargs: object) -> bool:
        raise RuntimeError("upload failed")

    monkeypatch.setattr(device_copy, "copy", failing_copy)
    with pytest.raises(RuntimeError, match="upload failed"):
        state.observe([_Request(1, [1], temperature=2.0)])
    monkeypatch.setattr(device_copy, "copy", copy)
    # The next step admits no one, and the flags still reach the device.
    state.observe([])
    assert state.shift_rows[:, 0].tolist() == [True, False, True, True, True]

    # A copy that is staged and then discarded, reported through its drop callback.
    def dropped_copy(
        site: CopySite,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        on_drop: Optional[Callable[[], None]] = None,
        **kwargs: object,
    ) -> bool:
        assert site is CopySite.SPEC_LOGIT_SHIFT_ROWS
        dropped.append(on_drop)
        return True

    monkeypatch.setattr(device_copy, "copy", dropped_copy)
    state.observe([_Request(3, [1], temperature=2.0)])
    dropped[0]()
    monkeypatch.setattr(device_copy, "copy", copy)
    state.observe([])
    assert state.shift_rows[:, 0].tolist() == [True, False, True, False, True]

    # And without the callback: the discarded step's request fails, and the next occupant of
    # its slot samples on the same side of 1.
    monkeypatch.setattr(device_copy, "copy", dropped_copy)
    state.observe([_Request(0, [1], temperature=2.0)])
    monkeypatch.setattr(device_copy, "copy", copy)
    state.observe([_Request(0, [1], temperature=2.0)])
    assert state.shift_rows[:, 0].tolist() == [False, False, True, False, True]


def test_worker_shifts_every_row_without_edit_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    def force_token(
        logits: torch.Tensor,
        spec_metadata: object,
        row_slots: torch.Tensor,
        intra_tokens: torch.Tensor,
        intra_valid: torch.Tensor,
    ) -> None:
        logits[:, 3] = _FLOAT32_MAX

    monkeypatch.setattr(penalty_ops, "apply_penalties", force_token)
    metadata = _spec_metadata(_state(), [1])
    metadata.logit_edit_state = None

    edited = _make_worker()._edit_target_logits(
        torch.zeros((1, VOCAB)),
        torch.empty((0, 2), dtype=torch.int32),
        num_contexts=1,
        batch_size=1,
        spec_metadata=metadata,
    )

    probs = torch.softmax(edited / 1e-5, dim=-1)[0]
    assert probs.tolist() == [1.0 if token == 3 else 0.0 for token in range(VOCAB)]


def test_worker_leaves_a_fully_banned_row_without_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(penalty_ops, "apply_penalties", lambda *args: None)
    state = _state()
    state.observe([_Request(1, [1], bad_words=[[token] for token in range(VOCAB)])])

    edited = _make_worker()._edit_target_logits(
        torch.zeros((1, VOCAB)),
        torch.empty((0, 2), dtype=torch.int32),
        num_contexts=1,
        batch_size=1,
        spec_metadata=_spec_metadata(state, [1]),
    )

    assert torch.isneginf(edited).all()


def test_single_token_bad_words_are_banned_on_every_row():
    state = _state()
    state.observe([_Request(1, [3, 4], bad_words=[[7], [2], []])])

    logits = torch.zeros((3, VOCAB))
    row_slots = torch.tensor([1, 1, 0])
    logit_edits.apply_bad_words(logits, state, row_slots, *_no_drafts(3))

    assert _banned(logits) == [[2, 7], [2, 7], []]
    assert torch.equal(logits[2], torch.zeros(VOCAB))


def test_multi_token_bad_word_needs_its_prefix_at_the_end_of_the_sequence():
    state = _state()
    # The sequences end with [.., 3, 4] and [.., 4, 3]; the word is 3 4 -> 9.
    state.observe(
        [
            _Request(0, [8, 3, 4], bad_words=[[3, 4, 9], [4, 6]]),
            _Request(1, [8, 4, 3], bad_words=[[3, 4, 9]]),
        ]
    )

    logits = torch.zeros((2, VOCAB))
    logit_edits.apply_bad_words(logits, state, torch.tensor([0, 1]), *_no_drafts(2))

    assert _banned(logits) == [[6, 9], []]


def test_bad_word_longer_than_the_sequence_does_not_match():
    state = _state()
    state.observe([_Request(0, [4], bad_words=[[3, 4, 9]])])

    logits = torch.zeros((1, VOCAB))
    logit_edits.apply_bad_words(logits, state, torch.tensor([0]), *_no_drafts(1))

    assert _banned(logits) == [[]]


def test_bad_word_prefix_is_matched_through_the_drafts_before_the_row():
    state = _state()
    state.observe([_Request(3, [8, 3], bad_words=[[3, 4, 9], [4, 5, 6, 1]])])

    # One generation request verifying the drafts 4 5 6: row p follows drafts[:p].
    drafts = torch.tensor([[4, 5, 6]]).expand(4, 3)
    valid = torch.arange(3).unsqueeze(0) < torch.arange(4).unsqueeze(1)
    logits = torch.zeros((4, VOCAB))
    logit_edits.apply_bad_words(logits, state, torch.full((4,), 3), drafts, valid)

    # After [.. 3]: nothing. After [.. 3 4]: 9. After [.. 4 5]: nothing. After [.. 4 5 6]: 1.
    assert _banned(logits) == [[], [9], [], [1]]


def test_rules_sharing_a_token_ban_it_when_either_matches():
    state = _state()
    state.observe([_Request(0, [1, 2], bad_words=[[5, 9], [2, 9], [7, 9]])])

    logits = torch.zeros((1, VOCAB))
    logit_edits.apply_bad_words(logits, state, torch.tensor([0]), *_no_drafts(1))

    assert _banned(logits) == [[9]]


def test_accepted_tokens_advance_the_tail():
    state = _state()
    request = _Request(2, [8, 3], bad_words=[[3, 4, 9]])
    state.observe([request])

    # Two of the three tokens are accepted; the third must not reach the tail.
    logit_edits.advance_tails(
        state, torch.tensor([2]), torch.tensor([[7, 3, 4]]), torch.tensor([2])
    )
    logits = torch.zeros((1, VOCAB))
    logit_edits.apply_bad_words(logits, state, torch.tensor([2]), *_no_drafts(1))
    assert _banned(logits) == [[]]

    logit_edits.advance_tails(
        state, torch.tensor([2]), torch.tensor([[4, 0, 0]]), torch.tensor([1])
    )
    logits = torch.zeros((1, VOCAB))
    logit_edits.apply_bad_words(logits, state, torch.tensor([2]), *_no_drafts(1))
    assert _banned(logits) == [[9]]


def test_tail_keeps_only_the_longest_prefix_a_rule_can_read():
    state = _state()
    # A word of the maximum length: its prefix fills the whole tail.
    word = [token % VOCAB for token in range(logit_edits.MAX_BAD_WORD_LEN)]
    request = _Request(0, [VOCAB - 1], bad_words=[word])
    state.observe([request])
    for token in word[:-1]:
        logit_edits.advance_tails(
            state, torch.tensor([0]), torch.tensor([[token]]), torch.tensor([1])
        )

    logits = torch.zeros((1, VOCAB))
    logit_edits.apply_bad_words(logits, state, torch.tensor([0]), *_no_drafts(1))

    assert _banned(logits) == [[word[-1]]]


def test_new_slot_occupant_drops_the_previous_edits():
    state = _state()
    state.observe([_Request(1, [3, 4], bias=_bias({2: 5.0}), bad_words=[[7], [3, 4, 9]])])
    state.observe([_Request(1, [3, 4])])

    logits = torch.zeros((1, VOCAB))
    row_slots = torch.tensor([1])
    logit_edits.apply_embedding_bias(logits, state, row_slots)
    logit_edits.apply_bad_words(logits, state, row_slots, *_no_drafts(1))

    assert torch.equal(logits, torch.zeros((1, VOCAB)))


class _FailingUpload:
    """Stands in for a device table whose row upload raises (a CUDA OOM, say)."""

    def index_copy_(self, *args: object) -> None:
        raise RuntimeError("upload failed")


def _fail_next_ban_upload(state: LogitEditState, request: _Request) -> None:
    """Observe ``request`` with the bad-words upload failing, after the bias upload."""
    ban_valid = state.ban_valid
    state.ban_valid = _FailingUpload()
    try:
        with pytest.raises(RuntimeError, match="upload failed"):
            state.observe([request])
    finally:
        state.ban_valid = ban_valid


def _edited_row(state: LogitEditState, slot: int) -> torch.Tensor:
    logits = torch.zeros((1, VOCAB))
    row_slots = torch.tensor([slot])
    logit_edits.apply_embedding_bias(logits, state, row_slots)
    logit_edits.apply_bad_words(logits, state, row_slots, *_no_drafts(1))
    return logits


def test_failed_upload_does_not_leave_the_previous_edits_to_the_next_occupant():
    """The step of a failed upload fails, but the executor keeps serving: the slot must
    not be recorded as neutral while its device rows still hold the previous edits."""
    state = _state()
    state.observe([_Request(1, [3], bias=_bias({2: 5.0}), bad_words=[[7]])])
    _fail_next_ban_upload(state, _Request(1, [3]))

    state.observe([_Request(1, [3])])

    assert torch.equal(_edited_row(state, 1), torch.zeros((1, VOCAB)))


def test_partly_uploaded_edits_do_not_reach_the_next_occupant():
    """The bias rows of a request are on the device when its bad-words upload raises."""
    state = _state()
    state.observe([_Request(1, [3], temperature=2.0)])
    # Its shift flag is not: the upload raises before it.
    _fail_next_ban_upload(
        state, _Request(1, [3], bias=_bias({2: 5.0}), bad_words=[[7]], temperature=0.5)
    )

    state.observe([_Request(1, [3], temperature=0.5)])

    assert torch.equal(_edited_row(state, 1), torch.zeros((1, VOCAB)))
    assert state.shift_rows[1].item()


def test_request_is_reloaded_after_its_upload_failed():
    state = _state()
    request = _Request(1, [3], bias=_bias({2: 5.0}), bad_words=[[7]])
    _fail_next_ban_upload(state, request)

    state.observe([request])

    row = _edited_row(state, 1)
    assert row[0, 2].item() == 5.0
    assert _banned(row) == [[7]]


def test_same_occupant_is_loaded_once():
    state = _state()
    request = _Request(1, [3, 4], bad_words=[[3, 4, 9]])
    state.observe([request])
    request.is_context_init_state = False
    # A stale host history must not overwrite the tail the device advanced.
    logit_edits.advance_tails(state, torch.tensor([1]), torch.tensor([[5]]), torch.tensor([1]))
    state.observe([request])

    logits = torch.zeros((1, VOCAB))
    logit_edits.apply_bad_words(logits, state, torch.tensor([1]), *_no_drafts(1))

    assert _banned(logits) == [[]]


def test_chunked_prefill_restarts_the_tail_at_the_last_chunk():
    state = _state()
    request = _Request(0, [8, 3, 4], bad_words=[[3, 4, 9]], last_chunk=False)
    state.observe([request])
    # The token sampled while the request is still prefilling is discarded.
    logit_edits.advance_tails(state, torch.tensor([0]), torch.tensor([[5]]), torch.tensor([1]))
    request.is_last_context_chunk = True
    state.observe([request])

    logits = torch.zeros((1, VOCAB))
    logit_edits.apply_bad_words(logits, state, torch.tensor([0]), *_no_drafts(1))

    assert _banned(logits) == [[9]]


def test_padding_requests_are_not_loaded():
    state = _state()
    state.observe(
        [
            _Request(None, [1], bad_words=[[7]]),
            _Request(state.dummy_row, [1], bad_words=[[7]]),
        ]
    )

    logits = torch.zeros((1, VOCAB))
    logit_edits.apply_bad_words(logits, state, torch.tensor([state.dummy_row]), *_no_drafts(1))

    assert _banned(logits) == [[]]
    assert state.shift_rows[state.dummy_row].item()


def _spec_metadata(state: LogitEditState, slots: list[int]) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        enable_penalty=True,
        penalty_state=None,
        logit_edit_state=state,
        vocab_size=VOCAB,
        batch_slot_ids=torch.tensor(slots, dtype=torch.int64),
        is_ragged_verify=False,
        verify_lens=None,
        qo_indptr=None,
        total_verify_tokens=None,
    )


def test_worker_edits_a_copy_in_bias_penalty_ban_order(monkeypatch):
    state = _state()
    # The largest bias on a banned token must not bring it back, nor set the row's maximum:
    # the ban comes last, then the shift.
    state.observe([_Request(1, [3], bias=_bias({7: _FLOAT32_MAX, 2: 1.0}), bad_words=[[7]])])
    metadata = _spec_metadata(state, [1])
    logits = torch.zeros((1, VOCAB), dtype=torch.bfloat16)
    seen = []

    def _record(logits, spec_metadata, row_slots, intra_tokens, intra_valid):
        seen.append(logits.clone())

    monkeypatch.setattr(penalty_ops, "apply_penalties", _record)

    edited = _make_worker()._edit_target_logits(
        logits,
        torch.empty((0, 2), dtype=torch.int32),
        num_contexts=1,
        batch_size=1,
        spec_metadata=metadata,
    )

    assert torch.equal(logits, torch.zeros_like(logits))
    assert edited.dtype == torch.float32
    # The penalties read the logits with the bias on them and the bans not yet applied.
    assert len(seen) == 1
    assert seen[0][0, 2].item() == 1.0
    assert not torch.isneginf(seen[0][0, 7])
    assert _banned(edited) == [[7]]
    assert edited[0, 2].item() - edited[0, 0].item() == 1.0


@pytest.mark.parametrize("width", [VOCAB // 2, VOCAB + 3], ids=["narrower", "wider"])
def test_worker_rejects_logits_the_tables_were_not_sized_for(width: int):
    """Admission accepts the edits on this deploy, so logits the token tables cannot index
    (an LM head wider than the model config's vocabulary) must not be decoded without them."""
    state = _state()
    state.observe([_Request(1, [3], bias=_bias({2: 1.0}), bad_words=[[7]])])
    metadata = _spec_metadata(state, [1])

    with pytest.raises(ValueError, match="enable_penalty"):
        _make_worker()._edit_target_logits(
            torch.zeros((1, width)),
            torch.empty((0, 2), dtype=torch.int32),
            num_contexts=1,
            batch_size=1,
            spec_metadata=metadata,
        )


def test_no_draft_step_applies_the_edits_and_advances_the_tail():
    """A step the draft length schedule leaves without speculation edits its one row per
    request and records the sampled token, so a later bad word still sees it."""
    state = _state()
    state.observe([_Request(1, [8, 3], bias=_bias({4: 2.0}), bad_words=[[3, 4, 9]])])
    metadata = _spec_metadata(state, [1])
    worker = _make_worker()
    worker._execute_guided_decoder_if_present = lambda logits: None
    worker._sample_tokens_for_batch = lambda logits, *args: logits.argmax(dim=-1)

    def step(logits: torch.Tensor, num_contexts: int) -> dict:
        return worker.skip_drafting(
            input_ids=None,
            position_ids=None,
            hidden_states=None,
            logits=logits,
            attn_metadata=types.SimpleNamespace(
                num_seqs=1, num_contexts=num_contexts, kv_cache_manager=None
            ),
            spec_metadata=metadata,
            draft_model=None,
        )

    # Prefill: only the bias separates the tokens, so token 4 follows [.. 8 3].
    logits = torch.zeros((1, VOCAB))
    outputs = step(logits, num_contexts=1)
    assert outputs["new_tokens"].tolist() == [[4]]
    assert outputs["logits"] is logits
    assert torch.equal(logits, torch.zeros((1, VOCAB)))

    # Generation: the sequence now ends with 3 4, which bans the model's favorite 9.
    logits = torch.zeros((1, VOCAB))
    logits[0, 9] = 5.0
    logits[0, 6] = 3.0
    outputs = step(logits, num_contexts=0)
    assert outputs["new_tokens"].tolist() == [[6]]


def test_vanilla_mtp_exact_match_verifies_against_the_edited_logits():
    """Vanilla MTP's exact-match branch goes through the logits-edit pass: a draft token
    the request's bad words ban is not accepted, and the tail follows what was accepted."""
    state = _state()
    # After [.. 3 4] the model's favorite 9 is banned; after [.. 4 6] token 2 is.
    state.observe([_Request(1, [8, 3], bad_words=[[3, 4, 9], [4, 6, 2]])])
    metadata = _spec_metadata(state, [1])
    metadata.runtime_draft_len = 2
    metadata.draft_tokens = torch.tensor([4, 9], dtype=torch.int32)
    metadata.use_rejection_sampling = False
    metadata.is_all_greedy_sample = True
    metadata.mtp_hidden_states_manager = types.SimpleNamespace(sa_manager=None)

    worker = MTPWorker.__new__(MTPWorker)
    torch.nn.Module.__init__(worker)
    worker.spec_config = types.SimpleNamespace(use_relaxed_acceptance_for_thinking=False)
    worker.is_thop = False
    worker.sa_enhancer = None

    def _exact_match(logits, draft_tokens, num_contexts, batch_size, spec_metadata):
        targets = logits.argmax(dim=-1).reshape(batch_size, -1)
        matches = (targets[:, :-1] == draft_tokens).to(torch.int32)
        return targets, 1 + torch.cumprod(matches, dim=1).sum(dim=1)

    worker._sample_and_accept_draft_tokens_base = _exact_match

    # The rows after token 3, after the draft 4 and after the draft 9.
    logits = torch.zeros((3, VOCAB))
    logits[0, 4] = 5.0
    logits[1, 9] = 5.0
    logits[1, 6] = 3.0
    logits[2, 5] = 5.0
    accepted_tokens, num_accepted_tokens = worker.sample_and_accept_draft_tokens(
        None, logits, metadata, types.SimpleNamespace(num_seqs=1, num_contexts=0)
    )

    assert num_accepted_tokens.tolist() == [2]
    assert accepted_tokens[0, :2].tolist() == [4, 6]

    following = torch.zeros((1, VOCAB))
    logit_edits.apply_bad_words(following, state, torch.tensor([1]), *_no_drafts(1))
    assert _banned(following) == [[2]]


def _reference_decode(
    table: torch.Tensor,
    prompt: list[int],
    num_tokens: int,
    bias: Optional[torch.Tensor],
    bad_words: list[list[int]],
) -> list[int]:
    """Greedy decode of the bigram model ``table``, editing one token's logits at a time."""
    tokens = list(prompt)
    for _ in range(num_tokens):
        logits = table[tokens[-1]].clone()
        if bias is not None:
            logits += bias
        for word in bad_words:
            prefix = word[:-1]
            if not prefix or tokens[-len(prefix) :] == prefix:
                logits[word[-1]] = float("-inf")
        tokens.append(int(logits.argmax()))
    return tokens[len(prompt) :]


@pytest.mark.parametrize("draft_len", [1, 3, 5])
def test_speculative_decode_matches_the_sequential_reference(draft_len: int):
    """Strict acceptance over the edited target logits decodes what a sequential decode
    with the same embedding bias and bad words does, for every request of the batch."""
    generator = torch.Generator().manual_seed(1234 + draft_len)
    table = torch.randn((VOCAB, VOCAB), generator=generator)
    num_tokens = 24
    prompts = [[1, 2, 3], [4, 5], [6]]
    slots = [3, 0, 2]

    # Request 0 carries edits chosen so that each of them changes its output: a bias, a ban
    # of the first token it would generate, and a ban of a 3-gram it then generates.
    bias = _bias({5: 0.75, 9: -1.25})
    first = _reference_decode(table, prompts[0], 1, bias, [])
    biased = _reference_decode(table, prompts[0], num_tokens, bias, [first])
    bad_words = [first, biased[1:4]]
    references = [
        _reference_decode(table, prompts[0], num_tokens, bias, bad_words),
        # Request 1 has a multi-token ban only; request 2 has no edits.
        None,
        _reference_decode(table, prompts[2], num_tokens, None, []),
    ]
    plain = _reference_decode(table, prompts[1], num_tokens, None, [])
    other_words = [plain[2:4], plain[5:9]]
    references[1] = _reference_decode(table, prompts[1], num_tokens, None, other_words)
    assert references[0] != biased
    assert references[1] != plain

    requests = [
        _Request(slots[0], prompts[0], bias=bias, bad_words=bad_words),
        _Request(slots[1], prompts[1], bad_words=other_words),
        _Request(slots[2], prompts[2]),
    ]
    batch = len(requests)
    state = _state()
    metadata = _spec_metadata(state, slots)
    worker = _make_worker()

    def draft(last_token: int) -> list[int]:
        """The drafter is the unedited model: its drafts ignore the bias and the bans."""
        drafts = []
        for _ in range(draft_len):
            last_token = int(table[last_token].argmax())
            drafts.append(last_token)
        return drafts

    # Prefill: every request samples its first token from one row.
    state.observe(requests)
    logits = torch.stack([table[request.tokens[-1]] for request in requests])
    edited = worker._edit_target_logits(
        logits, torch.empty((0, draft_len), dtype=torch.int32), batch, batch, metadata
    )
    accepted = edited.argmax(dim=-1, keepdim=True)
    worker._commit_accepted_tokens(
        (accepted, torch.ones(batch, dtype=torch.int32)), batch, metadata
    )
    generated = [[int(token)] for token in accepted[:, 0]]
    drafts = [draft(tokens[-1]) for tokens in generated]
    for request in requests:
        request.is_context_init_state = False

    num_accepted_drafts = 0
    while min(len(tokens) for tokens in generated) < num_tokens:
        # The host history is deliberately left stale: only the device tail follows the
        # accepted tokens, as with the overlap scheduler.
        state.observe(requests)
        inputs = torch.tensor([[tokens[-1]] + drafts[i] for i, tokens in enumerate(generated)])
        logits = table[inputs.reshape(-1)]
        draft_tokens = torch.tensor(drafts, dtype=torch.int32)
        edited = worker._edit_target_logits(logits, draft_tokens, 0, batch, metadata)
        targets = edited.argmax(dim=-1).reshape(batch, draft_len + 1)
        matches = (targets[:, :draft_len] == draft_tokens).to(torch.int32)
        num_accepted = 1 + torch.cumprod(matches, dim=1).sum(dim=1)
        worker._commit_accepted_tokens((targets, num_accepted), batch, metadata)
        for i in range(batch):
            count = int(num_accepted[i])
            num_accepted_drafts += count - 1
            generated[i].extend(targets[i, :count].tolist())
            drafts[i] = draft(generated[i][-1])

    for tokens, reference in zip(generated, references):
        assert tokens[:num_tokens] == reference
    # The test is only meaningful if drafts were accepted across the edited positions.
    assert num_accepted_drafts > 0
