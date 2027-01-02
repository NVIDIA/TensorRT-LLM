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
"""Guided decoder tests on real grammar matchers (xgrammar and llguidance).

The vocabulary is one token per byte (token id = byte value) plus an EOS token (256), so no tokenizer files are needed.
"""

import json
import math
from typing import List, NamedTuple

import llguidance
import numpy as np
import pytest
import torch

from tensorrt_llm._torch.pyexecutor import guided_decoder as guided_decoder_module
from tensorrt_llm._torch.pyexecutor.grammar_matcher import LLGuidanceMatcherFactory
from tensorrt_llm._torch.pyexecutor.guided_decoder import (
    CapturableGuidedDecoder,
    GuidedDecoder,
    GuidedRequest,
    GuidedRequests,
    rows_have_valid_token,
)
from tensorrt_llm.bindings.executor import GuidedDecodingParams
from tensorrt_llm.llmapi.llm_args import GuidedDecodingConfig

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

_VOCAB = 257  # 256 bytes and EOS
_EOS = 256
_BACKENDS = ["xgrammar", "llguidance"]


def _bytes_to_unicode() -> dict:
    """The GPT-2 byte-to-character table of byte-level BPE vocabularies."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    chars, extra = printable[:], 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(printable, map(chr, chars)))


def _byte_vocab_config(backend: str, missing: str = "") -> GuidedDecodingConfig:
    """The byte vocabulary; the token of byte `missing` is replaced by a placeholder no text can produce, so a
    grammar that needs that byte reaches a state without any valid token."""
    vocab = [bytes([i]) for i in range(256)] + [b"<EOS>"]
    encoded_vocab = [v.decode("latin-1") for v in vocab]
    if missing:
        encoded_vocab[ord(missing)] = "<missing>"
    if backend == "xgrammar":
        return GuidedDecodingConfig(encoded_vocab=encoded_vocab, stop_token_ids=[_EOS])
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    byte_to_char = _bytes_to_unicode()
    token_vocab = {byte_to_char[i]: i for i in range(256) if chr(i) != missing}
    if missing:
        token_vocab["<missing>"] = ord(missing)
    token_vocab["<EOS>"] = _EOS
    tokenizer = Tokenizer(models.BPE(vocab=token_vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<EOS>"])
    return GuidedDecodingConfig(
        backend=GuidedDecodingConfig.GuidedDecodingBackend.LLGUIDANCE,
        encoded_vocab=encoded_vocab,
        tokenizer_str=tokenizer.to_str(),
        stop_token_ids=[_EOS],
    )


def _regex(pattern: str) -> GuidedDecodingParams:
    return GuidedDecodingParams(GuidedDecodingParams.GuideType.REGEX, pattern)


_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 8},
        "age": {"type": "integer", "minimum": 0, "maximum": 120},
    },
    "required": ["name", "age"],
    "additionalProperties": False,
}
_JSON = GuidedDecodingParams(GuidedDecodingParams.GuideType.JSON_SCHEMA, json.dumps(_SCHEMA))


def _tokens(text: str) -> List[int]:
    return [ord(c) for c in text]


def _allowed(row: torch.Tensor) -> List[int]:
    """The token ids a bitmask row allows."""
    return [t for t in range(_VOCAB) if (int(row[t // 32]) >> (t % 32)) & 1]


def _context_step(params, num_requests: int, max_num_draft_tokens: int) -> GuidedRequests:
    """The last context chunk of requests 100.. in slots 0..: building it creates their matchers.
    `params` is one value for all requests or one per request."""
    params = params if isinstance(params, list) else [params] * num_requests
    return GuidedRequests(
        [
            GuidedRequest(
                guided_decoding_params=params[slot],
                request_id=100 + slot,
                seq_slot=slot,
                is_context_init_state=True,
                is_last_context_chunk=True,
                draft_tokens=[],
            )
            for slot in range(num_requests)
        ],
        num_contexts=num_requests,
        num_generations=0,
        max_num_draft_tokens=max_num_draft_tokens,
    )


def _generation_step(
    params, new_tokens: List[int], draft_tokens: List[List[int]], max_num_draft_tokens: int
) -> GuidedRequests:
    """A generation step of requests 100.. in slots 0..: each advances its matcher through its own drafted tokens."""
    params = params if isinstance(params, list) else [params] * len(new_tokens)
    return GuidedRequests(
        [
            GuidedRequest(
                guided_decoding_params=params[slot],
                request_id=100 + slot,
                seq_slot=slot,
                is_generation_in_progress_state=True,
                new_token=new_token,
                draft_tokens=drafted,
            )
            for slot, (new_token, drafted) in enumerate(zip(new_tokens, draft_tokens))
        ],
        num_contexts=0,
        num_generations=len(new_tokens),
        max_num_draft_tokens=max_num_draft_tokens,
    )


def _make_decoder(backend, num_sequences, num_draft, missing="", native_threads=0) -> GuidedDecoder:
    decoder = GuidedDecoder(
        _byte_vocab_config(backend, missing),
        max_num_sequences=num_sequences,
        vocab_size_padded=_VOCAB,
        max_num_draft_tokens=num_draft,
    )
    if native_threads:
        # Hand every step to the native batch fill with this many threads, instead of deciding from the measured
        # cost of the rows (that decision is tested on its own below).
        decoder._native_batch_fill = True
        decoder.grammar_matcher_factory.batch_thread_cost_s = (
            0.0  # estimate from the first request on
        )
        decoder._native_plan = lambda rest: (native_threads, 1e9) if rest >= 2 else (0, 0.0)
    return decoder


# --- the bitmask event's host wait ---------------------------------------------------------------------------------


@needs_gpu
@pytest.mark.usefixtures("host_completion_mode")
def test_the_bitmask_event_blocks_under_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The host waits on ``bitmask_event`` until the host functions the callers enqueued have run,
    so the decoder creates it through the host-completion factory, which makes it blocking under
    ``auto``. ``token_event`` only orders streams on the device and stays a default event."""
    real_event = torch.cuda.Event
    created = []

    def event(*args: bool, **kwargs: bool) -> torch.cuda.Event:
        made = real_event(*args, **kwargs)
        created.append((kwargs, made))
        return made

    monkeypatch.setattr(torch.cuda, "Event", event)
    decoder = _make_decoder("xgrammar", 1, 0)
    kwargs_of = {id(made): kwargs for kwargs, made in created}
    assert kwargs_of[id(decoder.bitmask_event)] == {"blocking": True}
    assert kwargs_of[id(decoder.token_event)] == {}


# --- dead-end check of a bitmask row ------------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize("vocab_size_padded", [64, 65, 95])
def test_rows_have_valid_token(vocab_size_padded):
    """A row is valid iff some bit below vocab_size_padded is set: every single bit counts (the sign bit too), and the
    padding bits of the last word, which the backends do not clear, never do."""
    words, tail = divmod(vocab_size_padded, 32)
    rows = np.zeros((vocab_size_padded + 2, words + (tail > 0)), dtype=np.int32)
    for token in range(vocab_size_padded):  # row `token` allows just that token
        rows[token, token // 32] = np.uint32(1 << (token % 32)).astype(np.int32)
    if tail:  # the row after the dead one holds only padding bits
        rows[vocab_size_padded + 1, -1] = np.uint32((0xFFFFFFFF << tail) & 0xFFFFFFFF).astype(
            np.int32
        )
    assert rows_have_valid_token(rows, vocab_size_padded) == [True] * vocab_size_padded + [
        False,
        False,
    ]


# --- build: native batch fill, dead ends, failures, rollback, on real matchers -------------------------------------


class _Built(NamedTuple):
    decoder: GuidedDecoder
    failed: list  # the (request id, message) failures the build reported
    enabled: torch.Tensor  # token mask of every row
    rows: torch.Tensor  # the bitmask rows that are enabled
    advanced: list
    guided: list
    batch_calls: int  # calls of the native batch fill


def _build_steps(backend, native_threads, specs, num_draft, missing="", tamper=None) -> _Built:
    """A context step, then a generation step of requests `specs` = [(params, new token, drafted tokens)], on real
    matchers; the result is what the generation build leaves behind."""
    n = len(specs)
    decoder = _make_decoder(backend, n, num_draft, missing, native_threads)
    factory, batch_calls = decoder.grammar_matcher_factory, []
    fill_batch = factory.fill_next_token_bitmask_batch
    factory.fill_next_token_bitmask_batch = lambda *args: (
        batch_calls.append(1),
        fill_batch(*args),
    )[1]
    params = [p for p, _, _ in specs]
    generation = _generation_step(
        params, [t for _, t, _ in specs], [d for _, _, d in specs], num_draft
    )
    assert decoder._build(_context_step(params, n, num_draft)) == []
    decoder.token_mask_host.zero_()
    if tamper is not None:
        tamper(decoder)
    failed = decoder._build(generation)
    rows = generation.num_bitmask_tokens
    enabled = decoder.token_mask_host[:rows].clone()
    return _Built(
        decoder,
        failed,
        enabled,
        decoder.bitmask_host[:rows][enabled.bool()].clone(),
        decoder.num_advanced_tokens[:n],
        decoder.num_guided_tokens[:n],
        len(batch_calls),
    )


def _serial_and_native(backend, specs, num_draft, missing="") -> _Built:
    """Build the step serially and through the native batch fill, require bit-identical results (failures, enabled
    rows, their masks, counters) and that the native fill was really used; return the serial result."""
    serial = _build_steps(backend, 0, specs, num_draft, missing)
    native = _build_steps(backend, 3, specs, num_draft, missing)
    # the same requests fail, in the same order (the library's message may word a matcher and its copy differently)
    assert [r for r, _ in serial.failed] == [r for r, _ in native.failed]
    assert all(m.startswith("Guided decoding error: ") for _, m in serial.failed + native.failed)
    assert torch.equal(serial.enabled, native.enabled)
    # Rows the build did not enable are never written and hold allocator contents: compare only the enabled ones.
    assert torch.equal(serial.rows, native.rows)
    assert serial.advanced == native.advanced and serial.guided == native.guided
    assert serial.batch_calls == 0 and native.batch_calls > 0
    return serial


def _poison(slot):
    """A tamper hook: make the matcher of `slot` fail whenever its mask is computed, by any fill path.

    The matcher stays alive for the build (it accepts any token and is not terminated), but its library matcher is
    broken: xgrammar refuses a mask after its stop token was accepted, llguidance leaves an error state after a
    refused token.
    """

    def tamper(decoder):
        matcher = decoder.grammar_matchers[slot]
        inner = matcher._matcher
        if hasattr(inner, "accept_token"):  # xgrammar
            for t in _tokens('{"name": "a", "age": 1}') + [_EOS]:
                assert inner.accept_token(t)
            assert inner.is_terminated()
        else:  # llguidance
            assert not inner.consume_token(ord("&"))
            assert inner.is_error()
        matcher.accept_token = lambda token_id: True
        matcher.is_terminated = lambda: False

    return tamper


@needs_gpu
@pytest.mark.parametrize("backend", _BACKENDS)
def test_native_batch_fill_equals_serial_fill(backend):
    """Six JSON-schema requests drafting different prefixes, one with a token the grammar rejects, two (with a
    healthy one in between) whose new token cannot start the object, and one regex request that ends in EOS: the
    native build reproduces the serial build, with the failures in request order."""
    num_draft = 4
    texts = ['{"name"', '{"name"', '{"na', '{"age', '{"name"', '{"name": "A", "age": 3}']
    failing = [1, 4]
    new_tokens = [ord("}" if slot in failing else "{") for slot in range(len(texts))]
    drafted = [_tokens(t[1 : 1 + num_draft]) for t in texts]
    drafted[2][2] = ord("}")  # not valid after '{"n': the grammar rejects it
    specs = [(_JSON, t, d) for t, d in zip(new_tokens, drafted)]
    specs.append((_regex("xy"), ord("x"), [ord("y"), _EOS, ord("z")]))  # stops at the EOS it drafts

    serial = _serial_and_native(backend, specs, num_draft)

    assert [request_id for request_id, _ in serial.failed] == [100 + slot for slot in failing]
    per_request = serial.enabled.view(len(specs), 1 + num_draft)
    assert all(
        per_request[slot].sum() == 0 for slot in failing
    )  # no row of a failed request stays enabled
    assert per_request[2].sum() < per_request[0].sum()  # drafting stops at the rejected token
    assert per_request[-1].tolist() == [1, 1, 0, 0, 0] and serial.advanced[-1] == 3
    # the grammar really constrains: a build that skipped it would allow every token
    assert all(len(_allowed(row)) < _VOCAB for row in serial.rows)


# A structural tag whose free text may take two tokens: the fill enforces the budget, so a build that skips a fill
# can accept a token that one that fills refuses.
_BUDGET = GuidedDecodingParams(
    GuidedDecodingParams.GuideType.STRUCTURAL_TAG,
    json.dumps(
        {
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": "<a>",
                "content": {"type": "any_text", "max_tokens": 2},
                "end": "</a>",
            },
        }
    ),
)


@needs_gpu
def test_native_build_fills_every_row_of_a_request_with_a_token_budget():
    """In a step that escalates to the native batch fill, requests whose fill changes their matcher are still built
    row by row: the build equals the serial one, which stops at the draft token past the budget."""
    num_draft = 6
    json_request = (_JSON, ord("{"), _tokens('"name"'))
    budgeted = (
        _BUDGET,
        ord("<"),
        _tokens("a>xyz<"),
    )  # "<a>", two free tokens, then "z" is past the budget
    serial = _serial_and_native(
        "xgrammar", [json_request, budgeted, budgeted, json_request], num_draft
    )

    per_request = serial.enabled.view(4, 1 + num_draft)
    assert per_request[1].tolist() == [1, 1, 1, 1, 1, 0, 0] and serial.advanced[1] == 5
    assert per_request[1].tolist() == per_request[2].tolist()


@needs_gpu
def test_dead_end_rows_fail_or_stop_guiding_only_where_they_occur():
    """Real dead ends: the token of byte 'q' does not exist, so a grammar that needs it has no valid token. A dead
    first row fails its request alone; a dead row after drafted tokens only stops guiding there, without failing."""
    num_draft = 2
    specs = [
        (_regex("xq"), ord("x"), []),  # dead at the first row
        (_regex("x[yz]+"), ord("x"), _tokens("yz")),  # healthy, all three rows
        (_regex("xyq"), ord("x"), _tokens("yz")),  # dead at the second row
    ]

    result = _serial_and_native("xgrammar", specs, num_draft, missing="q")

    assert [request_id for request_id, _ in result.failed] == [100]
    assert result.enabled.tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 0]
    assert result.guided == [0, 3, 1]
    assert result.advanced == [0, 3, 2]


@needs_gpu
def test_llguidance_dead_end_fails_only_its_request():
    """llguidance reports a state without a valid token as an error of its mask computation: that request fails
    and the rest of the batch keeps its rows."""
    specs = [(_regex("xq"), ord("x"), []), (_regex("x[yz]+"), ord("x"), _tokens("yz"))]

    result = _serial_and_native("llguidance", specs, 2, missing="q")

    assert [request_id for request_id, _ in result.failed] == [100]
    assert result.enabled.tolist() == [0, 0, 0, 1, 1, 1]


@needs_gpu
def test_a_draft_request_that_ends_drafting_rolls_back_to_where_it_was():
    """A draft request ends guided drafting quietly when it reaches a dead end (slot 0) or its new token is refused
    (slot 1); rolling the drafting back leaves each matcher where it was before the draft loop."""
    params = _regex("xq")
    decoder = _make_decoder("xgrammar", 2, 4, missing="q")
    assert decoder._build(_context_step(params, 2, 4)) == []
    draft = GuidedRequests(
        [
            GuidedRequest(
                guided_decoding_params=params,
                request_id=100 + slot,
                seq_slot=slot,
                is_generation_in_progress_state=True,
                new_token=ord(char),
                is_draft=True,
                draft_tokens=[],
            )
            for slot, char in enumerate("xz")
        ],
        num_contexts=0,
        num_generations=2,
        max_num_draft_tokens=4,
    )

    assert decoder._build(draft) == []

    assert decoder.is_draft_terminated[:2] == [True, True]
    assert decoder.token_mask_host[:2].tolist() == [0, 0]
    assert decoder.num_advanced_draft_tokens[:2] == [
        1,
        0,
    ]  # 'x' was consumed before the dead end, 'z' was not
    decoder._rollback_draft_tokens(draft)
    assert decoder.is_draft_terminated[:2] == [False, False]
    fresh = decoder.grammar_matcher_factory.create(params)
    for matcher in decoder.grammar_matchers[:2]:
        assert _matcher_allowed(matcher) == _matcher_allowed(fresh) == [ord("x")]


@needs_gpu
@pytest.mark.parametrize("backend", _BACKENDS)
def test_failing_mask_computation_fails_only_its_request(backend):
    """The library's batch call raises for the whole batch without saying for which matcher: the build redoes the rows
    one by one, fails the broken request alone, leaves the others bit-identical to a serial build, and suppresses the
    native fill for a while."""
    specs = [(_JSON, ord("{"), _tokens(t)) for t in ('"na', '"ag', '"na', '"na')]
    num_draft, poison = 3, 1

    serial = _build_steps(backend, 0, specs, num_draft, tamper=_poison(poison))
    native = _build_steps(backend, 4, specs, num_draft, tamper=_poison(poison))

    for built in (serial, native):
        assert [request_id for request_id, _ in built.failed] == [101]
        assert built.failed[0][1].startswith("Guided decoding error: ")
        assert built.enabled.tolist()[4:8] == [0, 0, 0, 0]  # none of its rows stays enabled
        assert built.advanced[poison] == 0  # nothing of it is left to roll back
        assert built.enabled.sum().item() == 3 * 4  # the healthy requests keep all their rows
    assert torch.equal(native.enabled, serial.enabled) and torch.equal(native.rows, serial.rows)
    assert native.advanced == serial.advanced
    assert native.batch_calls > 0  # the batch call was made (and failed), then redone one by one
    assert native.decoder._native_cooldown == 32 and serial.decoder._native_cooldown == 0


@needs_gpu
def test_native_build_fails_a_request_whose_matcher_cannot_be_copied():
    """Only that request fails, the others are built natively, and the native fill is paused for a while."""
    specs = [(_JSON, ord("{"), _tokens('"na')) for _ in range(3)]

    def tamper(decoder):
        decoder.grammar_matchers[1].fork = lambda: (_ for _ in ()).throw(
            RuntimeError("cannot copy")
        )

    built = _build_steps("xgrammar", 3, specs, 3, tamper=tamper)

    assert built.failed == [(101, "Guided decoding error: cannot copy")]
    assert built.enabled.tolist() == [1] * 4 + [0] * 4 + [1] * 4
    assert built.batch_calls > 0 and built.decoder._native_cooldown == 32


@needs_gpu
@pytest.mark.parametrize("backend", _BACKENDS)
def test_speculative_steps_see_the_masks_of_non_speculative_decoding(backend):
    """The speculative loop (build with drafted tokens, roll back the rejected ones, build again) must leave the
    matcher where plain token-by-token decoding of the same tokens has it: the rows of the second step equal the rows
    a non-speculative decoder builds after the same prefix. The second step consumes the target's own token straight
    after the rollback, which llguidance gets wrong unless its mask is recomputed in between."""
    params = _regex("a[0-9]+b|x[0-9]+c")

    def build(decoder, num_draft, new_token, drafted, num_accepted_draft_tokens=0):
        decoder.requests = _generation_step(params, [new_token], [drafted], num_draft)
        decoder.requests.requests[0].num_accepted_draft_tokens = num_accepted_draft_tokens
        assert decoder.build() == []
        return [
            _allowed(row) for row in decoder.bitmask_host[: decoder.requests.num_bitmask_tokens]
        ]

    def row_after(text):  # decoding the same tokens one by one
        decoder = _make_decoder(backend, 1, 0)
        assert decoder._build(_context_step(params, 1, 0)) == []
        return [build(decoder, 0, t, []) for t in _tokens(text)][-1][0]

    spec = _make_decoder(backend, 1, 2)
    assert spec._build(_context_step(params, 1, 2)) == []
    # drafts '1' and '2'; the target accepts '1' and samples '7' instead of '2'
    build(spec, 2, ord("a"), _tokens("12"), num_accepted_draft_tokens=1)
    spec.rollback_rejected_tokens()
    rows = build(spec, 2, ord("7"), _tokens("b"))[
        :2
    ]  # then 'b' is rejected too, and the target samples '8'
    spec.rollback_rejected_tokens()
    rows += build(spec, 2, ord("8"), [])[:1]

    assert rows == [row_after("a17"), row_after("a17b"), row_after("a178")]
    assert ord("b") in rows[0] and ord("c") not in rows[0]  # still on the 'a' branch


@needs_gpu
@pytest.mark.parametrize("backend", _BACKENDS)
def test_eos_ends_a_request_without_failure_or_rows_and_a_rollback_undoes_it(backend):
    params = _regex("xy")
    decoder = _make_decoder(backend, 1, 0)
    assert decoder._build(_context_step(params, 1, 0)) == []
    for token in _tokens("xy"):
        assert decoder._build(_generation_step(params, [token], [[]], 0)) == []

    assert decoder._build(_generation_step(params, [_EOS], [[]], 0)) == []

    matcher = decoder.grammar_matchers[0]
    assert matcher.is_terminated()
    assert decoder.token_mask_host[0].item() == 0 and decoder.num_guided_tokens[0] == 0
    matcher.rollback(1)  # undoes the EOS, not a grammar token
    assert not matcher.is_terminated()
    assert _matcher_allowed(matcher) == [_EOS]


@needs_gpu
def test_context_requests_own_one_row_each():
    """A paused request resumes as a context request that still carries (here valid-looking) placeholder drafts, and a
    request in a context chunk that is not its last builds nothing: neither fills the rows after its own, which belong
    to the next requests."""
    decoder = _make_decoder("xgrammar", 3, 2)
    params = _regex("[a-z]+")
    ctx = dict(guided_decoding_params=params, is_context_init_state=True)
    requests = GuidedRequests(
        [
            GuidedRequest(
                request_id=1,
                seq_slot=0,
                is_last_context_chunk=True,
                draft_tokens=_tokens("ab"),
                **ctx,
            ),
            GuidedRequest(
                request_id=2, seq_slot=1, is_last_context_chunk=False, draft_tokens=[], **ctx
            ),
            GuidedRequest(
                guided_decoding_params=params,
                request_id=3,
                seq_slot=2,
                is_generation_in_progress_state=True,
                new_token=ord("a"),
                draft_tokens=[],
            ),
        ],
        num_contexts=2,
        num_generations=1,
        max_num_draft_tokens=2,
    )
    decoder.grammar_matchers[2] = decoder.grammar_matcher_factory.create(params)

    assert decoder._build(requests) == []

    assert decoder.num_advanced_tokens[:3] == [1, 0, 1]
    assert decoder.token_mask_host[:5].tolist() == [
        1,
        0,
        1,
        0,
        0,
    ]  # rows 0 and 2, the generation request owns 3 rows


@needs_gpu
def test_drafts_beyond_the_runtime_draft_length_are_not_built():
    """The layout follows the runtime draft length, which can be below the decoder's: a request carrying more drafts
    must not write into the rows of the next one."""
    decoder = _make_decoder("xgrammar", 2, 2)
    params = _regex("[a-z]+")
    assert decoder._build(_context_step(params, 2, 1)) == []

    assert decoder._build(_generation_step(params, [ord("a")] * 2, [_tokens("bc")] * 2, 1)) == []

    assert decoder.token_mask_host[:4].tolist() == [1, 1, 1, 1] and decoder.num_guided_tokens[
        :2
    ] == [2, 2]


# --- when the native batch fill is used ----------------------------------------------------------------------------


def _native_decoder(backend="xgrammar", native_batch_fill=True) -> GuidedDecoder:
    decoder = GuidedDecoder(
        _byte_vocab_config(backend),
        max_num_sequences=4,
        vocab_size_padded=_VOCAB,
        native_batch_fill=native_batch_fill,
    )
    decoder._max_native_threads = 8
    return decoder


# (rows filled so far, their seconds, the slowest, requests so far, requests left, time to copy a matcher, escalate)
_PLAN_CASES = {
    "heavy rows": (20, 0.2, 0.012, 10, 40, None, True),
    "cheap rows": (20, 2e-4, 2e-5, 10, 40, None, False),
    "too few left": (20, 0.2, 0.012, 10, 1, None, False),
    "copies cost too much": (20, 0.2, 0.012, 10, 40, 1.0, False),
}


@pytest.mark.parametrize("case", list(_PLAN_CASES))
def test_native_plan_hands_over_only_heavy_steps(case):
    rows, fill_s, slowest, requests, rest, fork_s, escalate = _PLAN_CASES[case]
    decoder = _native_decoder()
    decoder._last_matcher = decoder.grammar_matcher_factory.create(_regex("[a-z]+"))
    decoder._fill_rows, decoder._fill_s, decoder._fill_max_s = rows, fill_s, slowest
    decoder._fill_requests, decoder._fork_s = requests, fork_s

    threads, _ = decoder._native_plan(rest)

    assert (threads >= 2) == escalate
    assert threads <= decoder._max_native_threads


def test_native_plan_goes_on_serially_when_the_matcher_cannot_be_copied():
    decoder = _native_decoder()
    decoder._last_matcher = decoder.grammar_matcher_factory.create(_regex("[a-z]+"))
    decoder._fill_rows, decoder._fill_s, decoder._fill_max_s, decoder._fill_requests = (
        20,
        0.2,
        0.012,
        10,
    )
    decoder._last_matcher.fork = lambda: (_ for _ in ()).throw(RuntimeError("cannot copy"))

    assert decoder._native_plan(40) == (0, 0.0)


@needs_gpu
@pytest.mark.parametrize("native_batch_fill", [False, True])
def test_cheap_steps_stay_serial_and_without_the_creator_flag_are_not_even_timed(native_batch_fill):
    decoder = _make_decoder("xgrammar", 16, 0)
    decoder._native_batch_fill = native_batch_fill
    decoder._max_native_threads = 4
    decoder.grammar_matcher_factory.batch_thread_cost_s = (
        1e-9  # reconsider handing over after every request
    )
    decoder.grammar_matcher_factory.fill_next_token_bitmask_batch = lambda *args: pytest.fail(
        "native fill used"
    )

    assert decoder._build(_context_step(_regex("[a-z]+"), 16, 0)) == []

    assert decoder.token_mask_host[:16].tolist() == [1] * 16
    assert (decoder._fill_rows > 0) == native_batch_fill


def test_escalation_cooldown_doubles_up_to_a_maximum_and_a_paying_build_resets_it():
    decoder = _native_decoder()
    lose, win = (True, False), (True, True)  # (the native call worked, the escalation paid)

    decoder._native_escalation_done(*lose)
    assert decoder._native_cooldown == 0  # one loss alone is tolerated
    decoder._native_escalation_done(*win)
    decoder._native_escalation_done(*lose)
    assert (
        decoder._native_cooldown == 0
    )  # and a win in between makes the losses not count as in a row
    lengths = []
    for _ in range(7):
        decoder._native_cooldown = 0  # skip the wait
        decoder._native_escalation_done(*lose)
        decoder._native_escalation_done(*lose)
        lengths.append(decoder._native_cooldown)
    assert lengths == [32, 64, 128, 256, 512, 1024, 1024]
    decoder._native_escalation_done(*win)
    assert decoder._native_backoff == 32  # a paying build forgets the long backoff too
    decoder._native_escalation_done(False, False)  # a native call that raised
    assert decoder._native_cooldown == 32  # starts the cooldown at once


@needs_gpu
def test_a_cooldown_keeps_the_native_fill_away_for_that_many_builds():
    """An escalated build that takes longer than its estimated serial time did not pay; two in a row suppress
    escalation for 32 builds, and then it is allowed again."""
    decoder = _make_decoder("xgrammar", 4, 0, native_threads=2)
    decoder._native_plan = lambda rest: (2, 1.0) if rest >= 2 else (0, 0.0)  # serial estimate: 1 s
    now = [0.0]

    def clock():  # every reading is 2 s later, so an escalated build takes 2 s > 1 s
        now[0] += 2.0
        return now[0]

    decoder._clock = clock
    calls = []
    fill_batch = decoder.grammar_matcher_factory.fill_next_token_bitmask_batch
    decoder.grammar_matcher_factory.fill_next_token_bitmask_batch = lambda *args: (
        calls.append(1),
        fill_batch(*args),
    )[1]

    def used_native() -> bool:
        before = len(calls)
        assert (
            decoder._build(_context_step(_regex("[a-z]+"), 4, 0)) == []
        )  # creates new matchers each time
        return len(calls) > before

    assert used_native() and used_native()  # two losses
    assert decoder._native_cooldown == 32
    assert not any(used_native() for _ in range(32))
    assert used_native()


# --- disagg generation matcher initialization and the capturable decoder -------------------------------------------

_INVALID = GuidedDecodingParams(GuidedDecodingParams.GuideType.JSON_SCHEMA, "{not json")


def _disagg_request(
    params, request_id: int, seq_slot: int, new_token: int = ord("a")
) -> GuidedRequest:
    return GuidedRequest(
        guided_decoding_params=params,
        request_id=request_id,
        seq_slot=seq_slot,
        is_generation_in_progress_state=True,
        is_generation_only_first_iteration=True,
        new_token=new_token,
        draft_tokens=[],
    )


def _unmasked(logits_row: torch.Tensor) -> List[int]:
    """The token ids whose logit was left alone by the bitmask (the input logits are zero)."""
    return torch.nonzero(logits_row == 0).flatten().tolist()


def _batch(*requests: GuidedRequest, num_draft: int = 0) -> GuidedRequests:
    return GuidedRequests(
        list(requests),
        num_contexts=0,
        num_generations=len(requests),
        max_num_draft_tokens=num_draft,
    )


@needs_gpu
def test_disagg_init_failure_fails_only_that_request():
    """A matcher that cannot be created (an invalid schema) fails its request at the next build, once, and the
    rollback passes leave its slot alone; the other request of the batch gets its matcher and stays guided."""
    decoder = _make_decoder("xgrammar", 2, 2)
    decoder.grammar_matchers[0] = decoder.grammar_matcher_factory.create(
        _regex("b")
    )  # left by an earlier request
    decoder.num_advanced_tokens[0], decoder.num_advanced_draft_tokens[0] = 3, 2
    requests = _batch(
        _disagg_request(_INVALID, 7, 0), _disagg_request(_regex("[a-z]+"), 8, 1), num_draft=2
    )

    decoder._init_disagg_gen_requests(requests)
    assert decoder.grammar_matchers[0] is None and decoder.grammar_matchers[1] is not None
    decoder._rollback_rejected_tokens(requests)  # would fail on the missing matcher
    decoder._rollback_draft_tokens(requests)
    failed = decoder._build(requests)

    assert [request_id for request_id, _ in failed] == [7]
    assert decoder.token_mask_host[:3].tolist() == [0, 0, 0]
    assert decoder.token_mask_host[3].item() == 1
    assert decoder._build(requests) == []  # reported once


# The CUDA driver runs the host functions on a thread of its own, which the threading module registers as a dummy
# thread and the leak check would report.
@needs_gpu
@pytest.mark.threadleak(enabled=False)
@pytest.mark.usefixtures("isolate_guided_decoder")
def test_capturable_decoder_reports_failures_per_batch_and_masks_the_logits():
    """Through the host functions, as the executor runs them: the build of a batch reports its failure through
    take_failed_requests only once the executor reports that batch complete; the guided requests' logits are masked
    by their grammar, the failed one's are not, and tokens come from the new-tokens buffer."""
    decoder = CapturableGuidedDecoder(
        _byte_vocab_config("xgrammar"),
        max_num_sequences=4,
        vocab_size_padded=_VOCAB,
        max_num_draft_tokens=0,
    )

    def step(requests: GuidedRequests, has_new_tokens=False) -> torch.Tensor:
        decoder.requests, decoder.active = requests, True
        decoder._hand_over_batch(has_new_tokens=has_new_tokens)
        logits = torch.zeros(requests.num_bitmask_tokens, _VOCAB, device="cuda")
        decoder.execute(logits)
        torch.cuda.synchronize()
        return logits.cpu()

    logits = step(_batch(_disagg_request(_INVALID, 7, 0), _disagg_request(_regex("a[0-9]"), 8, 1)))

    assert decoder.last_added_batch_id == 1
    assert (
        decoder.take_failed_requests(0) == []
    )  # not released before the executor completed batch 1
    failed = decoder.take_failed_requests(1)
    assert [request_id for request_id, _ in failed] == [7]
    assert decoder.take_failed_requests(1) == []
    assert torch.all(logits[0] == 0)  # request 7 stays unguided
    assert _unmasked(logits[1]) == _tokens("0123456789")  # request 8 consumed 'a'

    # batch 2: a healthy request in the failed slot, and request 8 continues with the token '5' from the buffer
    decoder.new_tokens[0, 1] = ord("5")
    request_8 = GuidedRequest(
        guided_decoding_params=_regex("a[0-9]"),
        request_id=8,
        seq_slot=1,
        prev_seq_slot=1,
        is_generation_in_progress_state=True,
        draft_tokens=[],
    )
    logits = step(_batch(_disagg_request(_regex("[a-z]+"), 9, 0), request_8), has_new_tokens=True)
    step(_batch(_disagg_request(_INVALID, 10, 2)))  # batch 3 fails

    assert decoder.take_failed_requests(2) == []
    assert [request_id for request_id, _ in decoder.take_failed_requests(3)] == [10]
    assert _unmasked(logits[0]) == _tokens("abcdefghijklmnopqrstuvwxyz") + [_EOS]
    assert _unmasked(logits[1]) == [_EOS]  # the grammar is complete after 'a5'


@needs_gpu
@pytest.mark.usefixtures("isolate_guided_decoder")
def test_new_tokens_buffer_is_not_read_for_a_context_request():
    """Stale buffer contents must not become the draft tokens of a request still in its context phase."""
    decoder = CapturableGuidedDecoder(
        _byte_vocab_config("xgrammar"),
        max_num_sequences=4,
        vocab_size_padded=_VOCAB,
        max_num_draft_tokens=2,
    )
    decoder.new_tokens.fill_(1936880243)
    decoder.new_tokens[:, 1] = torch.tensor([11, 21, 22], dtype=torch.int32)
    common = dict(guided_decoding_params=_regex("[a-z]+"), draft_tokens=[])
    context = GuidedRequest(
        request_id=1,
        seq_slot=0,
        prev_seq_slot=0,
        is_context_init_state=True,
        is_last_context_chunk=True,
        new_token=5,
        **common,
    )
    generation = GuidedRequest(
        request_id=2, seq_slot=1, prev_seq_slot=1, is_generation_in_progress_state=True, **common
    )

    decoder._read_new_tokens(
        GuidedRequests(
            [context, generation], num_contexts=1, num_generations=1, max_num_draft_tokens=2
        )
    )

    assert (context.new_token, context.draft_tokens) == (5, [])
    assert (generation.new_token, generation.draft_tokens) == (11, [21, 22])


@pytest.mark.cpu_only
def test_build_threads_never_asks_mpi(monkeypatch):
    """The decoder exists on the last pipeline stage only, so sizing the native threads must not enter MPI."""
    import tensorrt_llm._utils as utils

    calls = []
    monkeypatch.setattr(utils, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(utils, "local_mpi_comm", lambda: calls.append(1))
    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "1000000")
    assert (
        guided_decoder_module._build_threads() == 1
    )  # one CPU share per rank of the node, at least 1
    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "1")
    assert 1 <= guided_decoder_module._build_threads() <= 16
    monkeypatch.delattr(guided_decoder_module.os, "sched_getaffinity")  # not on every platform
    assert 1 <= guided_decoder_module._build_threads() <= 16
    assert calls == []


# --- llguidance matcher ---------------------------------------------------------------------------------------------


def _matcher_allowed(matcher) -> List[int]:
    mask = torch.zeros((1, math.ceil(_VOCAB / 32)), dtype=torch.int32)
    matcher.fill_next_token_bitmask(mask, 0)
    return _allowed(mask[0])


@pytest.mark.cpu_only
def test_llguidance_after_rollback_allows_what_a_fresh_matcher_allows():
    """Compute a mask, roll back, take the other branch of the grammar to the same lexer state: the mask must be the
    one a fresh matcher gives (llguidance >= 1.5.1 keeps the stale mask unless it is recomputed in between)."""
    grammar = 'start: branch\nbranch: "a" middle "b" | "x" middle "c"\nmiddle: /[0-9]+/\n'
    params = GuidedDecodingParams(GuidedDecodingParams.GuideType.EBNF_GRAMMAR, grammar)
    factory = LLGuidanceMatcherFactory(_byte_vocab_config("llguidance"), _VOCAB)

    def fed(text: str):
        matcher = factory.create(params)
        assert all(matcher.accept_token(t) for t in _tokens(text))
        return matcher

    matcher = fed("a1")
    assert ord("b") in _matcher_allowed(matcher)  # computes (and caches) the mask of this state
    matcher.rollback(2)
    assert matcher.accept_token(ord("x")) and matcher.accept_token(ord("1"))
    assert _matcher_allowed(matcher) == _matcher_allowed(fed("x1"))
    assert ord("c") in _matcher_allowed(matcher) and ord("b") not in _matcher_allowed(matcher)


@pytest.mark.cpu_only
def test_llguidance_mask_error_after_a_rollback_is_raised_not_hidden_by_eos():
    """llguidance records a failed mask computation without raising and then reports is_stopped(): accepting EOS
    must raise the error, not return True."""
    matcher = LLGuidanceMatcherFactory(_byte_vocab_config("llguidance"), _VOCAB).create(
        _regex("[a-z]+")
    )
    assert matcher.accept_token(ord("a")) and matcher.accept_token(ord("b"))
    matcher.rollback(1)
    assert not matcher._matcher.consume_token(
        ord("1")
    )  # leaves the library matcher in an error state
    with pytest.raises(ValueError, match="doesn't satisfy the grammar"):
        matcher.accept_token(_EOS)


@pytest.mark.cpu_only
@pytest.mark.parametrize("ready_tokenizer", [False, True])
def test_llguidance_rejects_ids_outside_the_vocabulary(ready_tokenizer):
    """An id outside the vocabulary is refused like in xgrammar and does not put the matcher into its permanent
    error state, also for a factory that was given a ready tokenizer."""
    config = _byte_vocab_config("llguidance")
    tokenizer = llguidance.LLTokenizer(config.tokenizer_str, n_vocab=_VOCAB, eos_token=_EOS)
    factory = LLGuidanceMatcherFactory(
        GuidedDecodingConfig() if ready_tokenizer else config,
        _VOCAB,
        tokenizer=tokenizer if ready_tokenizer else None,
    )
    matcher = factory.create(_regex("[a-z]{3}"))

    assert not any(matcher.accept_token(t) for t in (-1, _VOCAB, 1936880243))
    assert matcher.accept_token(ord("a")) and matcher.accept_token(ord("b"))


@pytest.mark.cpu_only
def test_llguidance_still_needs_the_rollback_workaround():
    """The rollback workaround of LLGuidanceMatcher costs one mask computation per rolled-back request and step. This
    reproduces the bug on the bare library matcher: when llguidance fixes it, this fails, and the workaround (and this
    test) can go."""
    grammar = 'start: branch\nbranch: "a" middle "b" | "x" middle "c"\nmiddle: /[0-9]+/\n'
    factory = LLGuidanceMatcherFactory(_byte_vocab_config("llguidance"), _VOCAB)

    def bare(text: str):
        matcher = factory.create(
            GuidedDecodingParams(GuidedDecodingParams.GuideType.EBNF_GRAMMAR, grammar)
        )
        for t in _tokens(text):
            assert matcher._matcher.consume_token(t)
        return matcher

    stale = bare("a1")
    _matcher_allowed(stale)  # computes (and caches) the mask of this state
    stale._matcher.rollback(2)
    assert stale._matcher.consume_token(ord("x")) and stale._matcher.consume_token(ord("1"))
    assert _matcher_allowed(stale) != _matcher_allowed(bare("x1")), (
        "llguidance no longer returns a stale mask after a rollback: remove _LLGUIDANCE_STALE_AFTER_ROLLBACK and "
        "the recompute in LLGuidanceMatcher.accept_token"
    )


@pytest.mark.cpu_only
def test_llguidance_native_fill_keeps_one_executor_and_close_releases_it():
    """The factory sizes one executor to the largest batch fill asked for (every executor keeps its threads), and
    close() drops it."""
    factory = LLGuidanceMatcherFactory(_byte_vocab_config("llguidance"), _VOCAB)
    matchers = [factory.create(_regex("[a-z]+")) for _ in range(2)]
    mask = torch.zeros((2, math.ceil(_VOCAB / 32)), dtype=torch.int32)
    largest = 0
    for threads in (2, 5, 3, 16, 4):
        largest = max(largest, threads)
        factory.fill_next_token_bitmask_batch(matchers, mask, [0, 1], threads)
        assert factory._executor_threads == largest
    assert factory._executor is not None
    factory.close()
    assert factory._executor is None


# --- rank split: two ranks played by two threads with stand-in MPI collectives ---------------------------------


def _native_threads(decoder: GuidedDecoder, threads: int) -> GuidedDecoder:
    """Make the build hand its requests to the native batch fill with `threads` threads from the first request on
    (0: never), instead of deciding from the measured cost of the rows. The serial time estimated for them is so long
    that the escalation always pays."""
    decoder._native_batch_fill = threads > 0
    decoder.grammar_matcher_factory.batch_thread_cost_s = 0.0 if threads else None
    decoder._native_plan = lambda rest: (threads, 1e9) if rest >= 2 else (0, 0.0)
    return decoder


class _SplitDecoder(GuidedDecoder):
    _supports_rank_split = True


def _split_batches():
    """Two grammars with different key names, so the same bitmask rows hold different masks in consecutive batches;
    each batch is a context step (creates the matchers) and a generation step (advances them through drafted tokens)."""
    import json

    from tensorrt_llm.bindings.executor import GuidedDecodingParams

    def batch(first: str, second: str, max_length: int):
        schema = {
            "type": "object",
            "properties": {
                first: {"type": "string", "maxLength": max_length},
                second: {"type": "integer"},
            },
            "required": [first, second],
            "additionalProperties": False,
        }
        params = GuidedDecodingParams(
            GuidedDecodingParams.GuideType.JSON_SCHEMA, json.dumps(schema)
        )
        texts = ['{"%s"' % first, '{"%s":"a' % first, '{"%s":"ab"' % first, '{"%s":"abc"' % first]
        return params, texts

    return [batch("n", "a", 2), batch("x", "y", 5)]


def _run_batch(decoder, params, texts, num_draft=3, before_generation=None):
    context = _context_step(params, len(texts), num_draft)
    assert decoder._build(context) == []
    if before_generation is not None:
        before_generation()
    generation = _generation_step(
        params,
        [ord("{")] * len(texts),
        [[ord(c) for c in text[1 : 1 + num_draft]] for text in texts],
        num_draft,
    )
    failed = decoder._build(generation)
    n = generation.num_bitmask_tokens
    enabled = decoder.token_mask_host[:n].clone()
    return failed, enabled, decoder.bitmask_host[:n][enabled.bool()].clone()


def _two_rank_setup(monkeypatch, warn_s: float = 0.3):
    """Decoders of rank 0 and 1 (built concurrently, as the shared-memory handshake needs both) and a threading
    barrier standing in for the MPI collectives. Every decoder gets a hard limit on its waits, so that a rank that
    fails to reach the outcome of its peer raises instead of hanging the test, and a short warning interval."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import tensorrt_llm._utils as utils

    barrier, box, local = threading.Barrier(2, timeout=30), {}, threading.local()

    def broadcast(obj, root=0):
        if local.rank == root:
            box["value"] = obj
        barrier.wait()
        value = box["value"]
        barrier.wait()
        return value

    monkeypatch.setattr(utils, "mpi_broadcast", broadcast)
    monkeypatch.setattr(utils, "mpi_allgather", lambda obj: (barrier.wait(), [obj, obj])[1])
    monkeypatch.setattr(utils, "global_mpi_size", lambda: 2)

    def make(rank):
        local.rank = rank
        return _SplitDecoder(
            _byte_vocab_config("xgrammar"),
            max_num_sequences=4,
            vocab_size_padded=257,
            max_num_draft_tokens=3,
            rank=rank,
            rank_split=(rank, 2),
        )

    with ThreadPoolExecutor(2) as pool:
        decoders = [f.result() for f in [pool.submit(make, r) for r in range(2)]]
    assert all(d._split is not None for d in decoders)
    for d in decoders:
        d._split.hard_limit_s = 10.0
        d._split.timeout_s = warn_s
    return decoders


def _reference_results(monkeypatch):
    decoder = GuidedDecoder(
        _byte_vocab_config("xgrammar"),
        max_num_sequences=4,
        vocab_size_padded=257,
        max_num_draft_tokens=3,
    )
    return [_run_batch(decoder, params, texts) for params, texts in _split_batches()]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rank_split_builds_the_unsplit_bitmask_over_two_batches(monkeypatch):
    """Two ranks, each filling half of the rows, end up with the unsplit bitmask on both, batch after batch."""
    from concurrent.futures import ThreadPoolExecutor

    reference = _reference_results(monkeypatch)
    ranks = _two_rank_setup(monkeypatch)

    def run(decoder):
        return [_run_batch(decoder, params, texts) for params, texts in _split_batches()]

    with ThreadPoolExecutor(2) as pool:
        per_rank = [f.result() for f in [pool.submit(run, d) for d in ranks]]
    for results in per_rank:
        for (failed, enabled, rows), (ref_failed, ref_enabled, ref_rows) in zip(results, reference):
            assert failed == ref_failed == []
            assert torch.equal(enabled, ref_enabled) and enabled.sum() > 0
            assert torch.equal(rows, ref_rows)
    assert not torch.equal(
        reference[0][2], reference[1][2]
    )  # the two batches really hold different masks


def _mixed_steps(params, texts, guided_slots, num_draft=3):
    """A context step and a generation step of requests in slots 0..3, of which only ``guided_slots`` are guided."""

    def params_of(slot):
        return params if slot in guided_slots else None

    context = GuidedRequests(
        [
            GuidedRequest(
                guided_decoding_params=params_of(slot),
                request_id=100 + slot,
                seq_slot=slot,
                is_context_init_state=True,
                is_last_context_chunk=True,
                draft_tokens=[],
            )
            for slot in range(len(texts))
        ],
        num_contexts=len(texts),
        num_generations=0,
        max_num_draft_tokens=num_draft,
    )
    generation = GuidedRequests(
        [
            GuidedRequest(
                guided_decoding_params=params_of(slot),
                request_id=100 + slot,
                seq_slot=slot,
                is_generation_in_progress_state=True,
                new_token=ord("{"),
                draft_tokens=[ord(c) for c in text[1 : 1 + num_draft]],
            )
            for slot, text in enumerate(texts)
        ],
        num_contexts=0,
        num_generations=len(texts),
        max_num_draft_tokens=num_draft,
    )
    return context, generation


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rank_split_copies_only_the_rows_of_guided_requests(monkeypatch):
    """In a batch with unguided requests the split builds the unsplit masks and leaves the rows of the unguided
    requests alone instead of copying every scheduled row."""
    from concurrent.futures import ThreadPoolExecutor

    params, texts = _split_batches()[0]
    guided = {1, 3}

    def run(decoder):
        context, generation = _mixed_steps(params, texts, guided)
        assert decoder._build(context) == []
        decoder.bitmask_host.fill_(-1)  # a row that is copied over shows
        assert decoder._build(generation) == []
        n = generation.num_bitmask_tokens
        enabled = decoder.token_mask_host[:n].clone()
        return enabled, decoder.bitmask_host[:n].clone()

    reference_enabled, reference_rows = run(
        GuidedDecoder(
            _byte_vocab_config("xgrammar"),
            max_num_sequences=4,
            vocab_size_padded=257,
            max_num_draft_tokens=3,
        )
    )
    ranks = _two_rank_setup(monkeypatch)
    with ThreadPoolExecutor(2) as pool:
        per_rank = [f.result() for f in [pool.submit(run, d) for d in ranks]]
    unguided = torch.tensor([slot not in guided for slot in range(4) for _ in range(4)])
    for enabled, rows in per_rank:
        assert torch.equal(enabled, reference_enabled) and enabled.sum() > 0
        assert torch.equal(rows[enabled.bool()], reference_rows[enabled.bool()])
        assert (rows[unguided] == -1).all()  # untouched


def _two_rank_batches(ranks, inject=None, restore=None):
    """Both ranks (threads) build the first batch (with ``inject(rank, decoder)`` called before its generation step),
    then the second batch after ``restore(rank, decoder)``. Returns per rank (failed, enabled, rows, healthy)."""
    from concurrent.futures import ThreadPoolExecutor

    def run(rank, decoder):
        params, texts = _split_batches()[0]
        hook = (lambda: inject(rank, decoder)) if inject else None
        failed, enabled, rows = _run_batch(decoder, params, texts, before_generation=hook)
        if restore:
            restore(rank, decoder)
        healthy = _run_batch(decoder, *_split_batches()[1])
        return failed, enabled, rows, healthy

    with ThreadPoolExecutor(2) as pool:
        return [f.result() for f in [pool.submit(run, r, d) for r, d in enumerate(ranks)]]


def _assert_same_outcome(results, reference, failed_ids, failed_slots=()):
    """Every rank reports the same failed requests for the batch, enables the same rows (those of the failed requests
    are cleared), and builds the next batch like the unsplit reference."""
    ref_enabled, ref_rows = reference[0][1], reference[0][2]
    expected = ref_enabled.clone()
    for slot in failed_slots:
        expected[slot * 4 : slot * 4 + 4] = 0  # 3 draft tokens: 4 rows per request
    keep = [i for i, row in enumerate(ref_enabled.nonzero().flatten().tolist()) if expected[row]]
    for failed, enabled, rows, healthy in results:
        assert sorted(request_id for request_id, _ in failed) == failed_ids
        assert len(failed) == len(failed_ids)  # each reported once
        assert torch.equal(enabled, expected)
        assert torch.equal(rows, ref_rows[keep])
        assert healthy[0] == []
        assert torch.equal(healthy[1], reference[1][1]) and torch.equal(healthy[2], reference[1][2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rank_split_a_late_peer_fails_nothing_on_any_rank(monkeypatch):
    """A peer that publishes later than the warning interval only delays the batch: no rank fails anything, no
    rank gives up on the split, and the ranks keep building the unsplit bitmask, batch after batch."""
    import time

    reference = _reference_results(monkeypatch)
    warnings = []
    monkeypatch.setattr(
        guided_decoder_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg)
    )
    ranks = _two_rank_setup(monkeypatch, warn_s=0.2)

    def stall(rank, decoder):
        if rank == 1:
            time.sleep(0.8)

    start = time.monotonic()
    # the stall is injected before the generation step of the first batch; the context step before it is on time
    results = _two_rank_batches(ranks, inject=stall)
    assert time.monotonic() - start >= 0.8
    _assert_same_outcome(results, reference, failed_ids=[])
    assert any("waited" in w for w in warnings)  # the wait was visible in the log


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rank_split_a_slow_reader_does_not_split_the_next_batch(monkeypatch):
    """The wait at the start of a batch (for the peers to finish reading the previous one) has no deadline either: a
    peer that is slow to mark the previous batch done delays the next batch on every rank and fails nothing."""
    import time

    reference = _reference_results(monkeypatch)
    ranks = _two_rank_setup(monkeypatch, warn_s=0.2)
    original = guided_decoder_module._RankSplit.mark_done

    def slow_mark_done(self):
        if self.rank == 1 and self._n == 1:
            time.sleep(0.8)  # the peer's reads of the first split build take long
        original(self)

    monkeypatch.setattr(guided_decoder_module._RankSplit, "mark_done", slow_mark_done)
    _assert_same_outcome(_two_rank_batches(ranks), reference, failed_ids=[])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("failing_rank", [0, 1])
def test_rank_split_a_request_failing_on_one_rank_fails_on_every_rank(monkeypatch, failing_rank):
    """The matcher of one request raises while accepting a token on one rank only (the other rank's matcher is fine):
    every rank fails that request in the same batch, once, and no row of it stays enabled."""
    reference = _reference_results(monkeypatch)
    ranks = _two_rank_setup(monkeypatch)

    def inject(rank, decoder):
        if rank == failing_rank:

            def accept(token_id):
                raise ValueError("cannot accept")

            decoder.grammar_matchers[2].accept_token = accept

    results = _two_rank_batches(ranks, inject=inject)
    _assert_same_outcome(results, reference, failed_ids=[102], failed_slots=[2])
    assert [m for _, m in results[failing_rank][0]] == ["Guided decoding error: cannot accept"]
    assert [m for _, m in results[1 - failing_rank][0]] == [
        "Guided decoding error: the request failed on a rank"
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("failing_rank", [0, 1])
def test_rank_split_a_matcher_that_cannot_be_created_on_one_rank_fails_the_request_on_every_rank(
    monkeypatch, failing_rank
):
    """A request in its context step owns a single row, filled by one rank only. A matcher that cannot be created on
    the rank that does not fill that row must still fail the request on the rank that does (and the other way round):
    nothing in the row tags tells the filling rank. Slot 2's row belongs to rank 0."""
    from concurrent.futures import ThreadPoolExecutor

    from tensorrt_llm.bindings.executor import GuidedDecodingParams

    reference = _reference_results(monkeypatch)
    ranks = _two_rank_setup(monkeypatch)
    params = _split_batches()[0][0]
    bad = GuidedDecodingParams(GuidedDecodingParams.GuideType.JSON_SCHEMA, "{not json")

    def run(rank, decoder):
        context = _context_step(params, 4, 3)
        if rank == failing_rank:
            context.requests[2].guided_decoding_params = bad  # this rank cannot create the matcher
        failed = decoder._build(context)
        enabled = decoder.token_mask_host[:4].tolist()
        healthy = _run_batch(decoder, *_split_batches()[1])
        return failed, enabled, healthy

    with ThreadPoolExecutor(2) as pool:
        results = [f.result() for f in [pool.submit(run, r, d) for r, d in enumerate(ranks)]]
    for failed, enabled, healthy in results:
        assert [request_id for request_id, _ in failed] == [102]
        assert enabled == [1, 1, 0, 1]
        assert healthy[0] == []
        assert torch.equal(healthy[1], reference[1][1]) and torch.equal(healthy[2], reference[1][2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rank_split_an_init_failure_on_one_rank_fails_the_request_on_every_rank(monkeypatch):
    """A matcher that could not be created on one rank (reported by the next build as an init failure) fails the
    request on the other ranks too."""
    reference = _reference_results(monkeypatch)
    ranks = _two_rank_setup(monkeypatch)

    def inject(rank, decoder):
        if rank == 1:
            decoder.init_failed_requests = [(101, "Guided decoding error: cannot create a matcher")]

    results = _two_rank_batches(ranks, inject=inject)
    _assert_same_outcome(results, reference, failed_ids=[101], failed_slots=[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rank_split_an_exception_escaping_the_build_fails_the_batch_on_every_rank(monkeypatch):
    """Whatever escapes the build of one rank, that rank still takes part in the exchange: the peer neither hangs nor
    builds alone. Every request of the batch fails on every rank, and the next batch is built correctly."""
    reference = _reference_results(monkeypatch)
    ranks = _two_rank_setup(monkeypatch)

    def inject(rank, decoder):
        if rank == 1:

            def boom(items, requests):
                raise RuntimeError("boom")

            decoder._build_items = boom

    def restore(rank, decoder):
        decoder.__dict__.pop("_build_items", None)

    results = _two_rank_batches(ranks, inject=inject, restore=restore)
    _assert_same_outcome(
        results, reference, failed_ids=[100, 101, 102, 103], failed_slots=[0, 1, 2, 3]
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rank_split_the_hard_limit_raises_instead_of_hanging_on_a_missing_peer(monkeypatch):
    """With no peer ever publishing, the wait does not decide a failure by itself: it warns, and only the optional
    hard limit ends it, by raising."""
    warnings = []
    monkeypatch.setattr(
        guided_decoder_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg)
    )
    rank0, _ = _two_rank_setup(monkeypatch)  # rank 1 exists but never builds
    rank0._split.timeout_s, rank0._split.hard_limit_s = 0.1, 0.5
    params, _ = _split_batches()[0]
    with pytest.raises(TimeoutError, match="hard limit"):
        rank0._build(_context_step(params, 4, 3))
    assert len(warnings) >= 2 and "still waiting for ranks [1]" in warnings[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("threads", [(2, 2), (2, 0), (0, 2)], ids=["both", "rank0", "rank1"])
def test_rank_split_with_native_fill_builds_the_unsplit_bitmask(monkeypatch, threads):
    """The native batch fill under the split (on both ranks, or on one rank only) gives every rank the unsplit
    bitmask, and runs exactly on the ranks that were set to use it."""
    reference = _reference_results(monkeypatch)
    ranks = _two_rank_setup(monkeypatch)
    calls = [0, 0]
    for r, (d, t) in enumerate(zip(ranks, threads)):
        _native_threads(d, t)
        batch_fill = d.grammar_matcher_factory.fill_next_token_bitmask_batch
        d.grammar_matcher_factory.fill_next_token_bitmask_batch = lambda *a, _f=batch_fill, _r=r: (
            calls.__setitem__(_r, calls[_r] + 1),
            _f(*a),
        )[1]
    _assert_same_outcome(_two_rank_batches(ranks), reference, failed_ids=[])
    assert [c > 0 for c in calls] == [t > 0 for t in threads], calls


class _FillFails:
    """A copy of a matcher whose fill raises."""

    def __init__(self, matcher):
        self._matcher = matcher

    def __getattr__(self, name):
        return getattr(self._matcher, name)

    def fill_next_token_bitmask(self, *args):
        raise RuntimeError("cannot fill")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("failing_rank", [0, 1])
@pytest.mark.parametrize("what", ["fork", "fill"])
def test_rank_split_with_native_fill_a_failure_on_one_rank_fails_the_request_on_every_rank(
    monkeypatch, failing_rank, what
):
    """The native build on one rank cannot copy the matcher of a request, or fails to fill its rows (batch call, then
    row by row): every rank fails that request once, none of its rows stays enabled, and the next batch is right."""
    reference = _reference_results(monkeypatch)
    ranks = _two_rank_setup(monkeypatch)
    for d in ranks:
        _native_threads(d, 2)

    def inject(rank, decoder):
        if rank != failing_rank:
            return
        matcher = decoder.grammar_matchers[2]
        if what == "fork":

            def fork():
                raise RuntimeError("cannot fork")
        else:
            real_fork = matcher.fork

            def fork():
                return _FillFails(real_fork())

        matcher.fork = fork

    def restore(rank, decoder):
        decoder.grammar_matchers[2].__dict__.pop("fork", None)

    results = _two_rank_batches(ranks, inject=inject, restore=restore)
    _assert_same_outcome(results, reference, failed_ids=[102], failed_slots=[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rank_split_an_owner_whose_fill_fails_fails_the_request_on_every_rank(monkeypatch):
    """The owner of a row cannot fill it: it must tell the other ranks, which otherwise would enable the row
    and read the previous batch's content. Both ranks fail the same requests, nothing stays enabled, and the next
    batch is built correctly."""
    from concurrent.futures import ThreadPoolExecutor

    reference = _reference_results(monkeypatch)
    ranks = _two_rank_setup(monkeypatch)
    params, texts = _split_batches()[0]

    def run(rank, decoder):
        slots = range(4)
        context = GuidedRequests(
            [
                GuidedRequest(
                    guided_decoding_params=params,
                    request_id=100 + i,
                    seq_slot=i,
                    is_context_init_state=True,
                    is_last_context_chunk=True,
                    draft_tokens=[],
                )
                for i in slots
            ],
            num_contexts=4,
            num_generations=0,
            max_num_draft_tokens=3,
        )
        assert decoder._build(context) == []
        if rank == 0:  # rank 0 owns the even rows: the first row of every request
            for slot in slots:
                decoder.grammar_matchers[slot].fill_next_token_bitmask = lambda bitmask, index: (
                    _ for _ in ()
                ).throw(RuntimeError("cannot fill"))
        generation = GuidedRequests(
            [
                GuidedRequest(
                    guided_decoding_params=params,
                    request_id=100 + i,
                    seq_slot=i,
                    is_generation_in_progress_state=True,
                    new_token=ord("{"),
                    draft_tokens=[ord(c) for c in texts[i][1:4]],
                )
                for i in slots
            ],
            num_contexts=0,
            num_generations=4,
            max_num_draft_tokens=3,
        )
        failed = decoder._build(generation)
        enabled = decoder.token_mask_host[: generation.num_bitmask_tokens].clone()
        healthy = _run_batch(
            decoder, *_split_batches()[1]
        )  # the next batch, with no failure injected
        return failed, enabled, healthy

    with ThreadPoolExecutor(2) as pool:
        results = [f.result() for f in [pool.submit(run, r, d) for r, d in enumerate(ranks)]]
    for failed, enabled, healthy in results:
        assert [request_id for request_id, _ in failed] == [100, 101, 102, 103]
        assert enabled.sum().item() == 0  # no row of a failed request stays enabled, on either rank
        assert (
            healthy[0] == []
            and torch.equal(healthy[1], reference[1][1])
            and torch.equal(healthy[2], reference[1][2])
        )
    # the cause is logged by the owner; every rank reports the failure the same way, from the shared slot words
    assert results[0][0] == results[1][0]
    assert all("failed on a rank" in message for _, message in results[0][0])


def _budget_steps(decoder, tamper=None, steps=2):
    """A context step creating four matchers (three with a token budget, one JSON), then generation steps in which a
    budgeted request reaches its budget and drafts a token past it. Returns per step (failed, token mask, rows)."""
    params = [_BUDGET, _BUDGET, _JSON, _BUDGET]
    assert decoder._build(_context_step(params, 4, 3)) == []
    if tamper is not None:
        tamper(decoder)
    results = []
    for new, drafts in (
        ("<<{<", ["a>x", "a>x", '"na', "a>x"]),
        ("yymy", ["z</", "z</", 'e":', "z</"]),
    )[:steps]:
        step = _generation_step(params, _tokens(new), [_tokens(d) for d in drafts], 3)
        failed = decoder._build(step)
        n = step.num_bitmask_tokens
        enabled = decoder.token_mask_host[:n].clone()
        results.append((failed, enabled, decoder.bitmask_host[:n][enabled.bool()].clone()))
    return results


def _two_rank_budget_steps(ranks, tamper=None, steps=2):
    from concurrent.futures import ThreadPoolExecutor

    def run(rank, decoder):
        hook = (lambda d: tamper(rank, d)) if tamper else None
        return _budget_steps(decoder, hook, steps)

    with ThreadPoolExecutor(2) as pool:
        return [f.result() for f in [pool.submit(run, r, d) for r, d in enumerate(ranks)]]


@needs_gpu
@pytest.mark.parametrize("threads", [(0, 0), (2, 0), (0, 2)], ids=["serial", "rank0", "rank1"])
def test_rank_split_with_a_token_budget_gives_every_rank_the_unsplit_build(monkeypatch, threads):
    """A token budget makes the fill change the matcher, so a rank that skips the rows it does not own would accept
    draft tokens another rank refuses. Every rank also fills those rows (into a scratch row), whatever its native
    threads: no rank fails, and each enables exactly the rows of an unsplit build."""
    reference = _budget_steps(
        GuidedDecoder(
            _byte_vocab_config("xgrammar"),
            max_num_sequences=4,
            vocab_size_padded=_VOCAB,
            max_num_draft_tokens=3,
        )
    )
    assert reference[1][1].view(4, 4)[0].tolist() == [
        1,
        0,
        0,
        0,
    ]  # the budget refuses "z" in the second step
    ranks = _two_rank_setup(monkeypatch)
    for decoder, t in zip(ranks, threads):
        _native_threads(decoder, t)
    for per_step in _two_rank_budget_steps(ranks):
        for (failed, enabled, rows), (_, ref_enabled, ref_rows) in zip(per_step, reference):
            assert failed == []
            assert torch.equal(enabled, ref_enabled) and torch.equal(rows, ref_rows)


@needs_gpu
def test_rank_split_fails_a_request_on_every_rank_when_the_ranks_built_different_rows(monkeypatch):
    """Whatever makes two ranks accept different draft tokens (here one matcher refusing the first draft token on
    one rank only), no rank decides alone: both fail the request, with the same message, and the others are built
    as before."""
    reference = _budget_steps(
        GuidedDecoder(
            _byte_vocab_config("xgrammar"),
            max_num_sequences=4,
            vocab_size_padded=_VOCAB,
            max_num_draft_tokens=3,
        ),
        steps=1,
    )
    ranks = _two_rank_setup(monkeypatch)

    def refuse_a_draft(rank, decoder):
        if rank == 1:
            matcher, accept, calls = (
                decoder.grammar_matchers[2],
                decoder.grammar_matchers[2].accept_token,
                [],
            )
            matcher.accept_token = lambda t: (calls.append(t), accept(t) and len(calls) != 2)[1]

    results = _two_rank_budget_steps(ranks, tamper=refuse_a_draft, steps=1)
    expected = reference[0][1].clone()
    expected[8:12] = 0  # the rows of request 102 (slot 2)
    for [(failed, enabled, rows)] in results:
        assert failed == [(102, "Guided decoding error: the ranks built different rows")]
        assert torch.equal(enabled, expected)
        assert torch.equal(
            rows, reference[0][2][expected[reference[0][1].nonzero().flatten()].bool()]
        )


def _unmasked_tokens(logits_row: torch.Tensor) -> set[int]:
    return set(torch.nonzero(torch.isfinite(logits_row), as_tuple=False).flatten().tolist())


def _capturable_req(
    req_id: int,
    slot: int,
    pattern: str,
    *,
    is_gen: bool = False,
    last_token: int | None = None,
    draft_tokens: list[int] | None = None,
):
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
    from tensorrt_llm.bindings.executor import SamplingConfig

    req = LlmRequest(
        request_id=req_id,
        max_new_tokens=16,
        input_tokens=[ord("x")],
        sampling_config=SamplingConfig(),
        is_streaming=False,
        guided_decoding_params=_regex(pattern),
    )
    req.py_seq_slot = slot
    req.py_draft_tokens = list(draft_tokens or [])
    if is_gen:
        req.state = LlmRequestState.GENERATION_IN_PROGRESS
        if last_token is not None:
            req.add_new_token(last_token, 0)
    return req


@needs_gpu
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.usefixtures("isolate_guided_decoder")
def test_capturable_execute_draft_batch_rolls_back_at_runtime_draft_len(backend: str) -> None:
    """execute_draft_batch rolls back draft advances at runtime_draft_len - 1 when lower than max_num_draft_tokens."""
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    decoder = CapturableGuidedDecoder(
        _byte_vocab_config(backend),
        max_num_sequences=4,
        vocab_size_padded=_VOCAB,
        max_num_draft_tokens=4,
    )

    ctx_batch = ScheduledRequests()
    ctx_batch.context_requests_last_chunk = [_capturable_req(100, slot=0, pattern="abcde")]
    decoder.add_batch(ctx_batch, runtime_draft_len=2)
    ctx_logits = torch.zeros((1, _VOCAB), device="cuda", dtype=torch.float32)
    decoder.execute(ctx_logits)
    torch.cuda.synchronize()
    assert _unmasked_tokens(ctx_logits[0]) == {ord("a")}
    assert decoder.take_failed_requests(decoder.last_added_batch_id) == []

    accepted = torch.tensor([1], dtype=torch.int32, device="cuda")
    for step, tok, expected_char in ((0, ord("a"), "b"), (1, ord("b"), "c")):
        draft_in = torch.tensor([tok], dtype=torch.int32, device="cuda")
        decoder.add_draft_batch(draft_in, accepted, draft_step=step)
        draft_logits = torch.zeros((1, _VOCAB), device="cuda", dtype=torch.float32)
        decoder.execute_draft_batch(draft_logits, draft_step=step)
        torch.cuda.synchronize()
        assert _unmasked_tokens(draft_logits[0]) == {ord(expected_char)}

    assert decoder.num_advanced_draft_tokens[0] == 0
    assert decoder.is_draft_terminated[0] is False

    gen_batch = ScheduledRequests()
    gen_batch.generation_requests = [
        _capturable_req(
            100,
            slot=0,
            pattern="abcde",
            is_gen=True,
            last_token=ord("a"),
            draft_tokens=[ord("b"), ord("c")],
        )
    ]
    decoder.add_batch(gen_batch, runtime_draft_len=2)
    gen_logits = torch.zeros((3, _VOCAB), device="cuda", dtype=torch.float32)
    decoder.execute(gen_logits)
    torch.cuda.synchronize()

    assert decoder.take_failed_requests(decoder.last_added_batch_id) == []
    assert _unmasked_tokens(gen_logits[0]) == {ord("b")}
    assert _unmasked_tokens(gen_logits[1]) == {ord("c")}
    assert _unmasked_tokens(gen_logits[2]) == {ord("d")}


@needs_gpu
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.usefixtures("isolate_guided_decoder")
def test_capturable_draft_terminated_resets_across_steps_and_slot_reuse(backend: str) -> None:
    """Draft termination resets at runtime_draft_len - 1 and when a slot is reused via _start_request."""
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    decoder = CapturableGuidedDecoder(
        _byte_vocab_config(backend),
        max_num_sequences=4,
        vocab_size_padded=_VOCAB,
        max_num_draft_tokens=4,
    )

    ctx_batch = ScheduledRequests()
    ctx_batch.context_requests_last_chunk = [_capturable_req(100, slot=0, pattern="ab")]
    decoder.add_batch(ctx_batch, runtime_draft_len=1)
    decoder.execute(torch.zeros((1, _VOCAB), device="cuda", dtype=torch.float32))
    torch.cuda.synchronize()

    decoder.add_draft_batch(
        torch.tensor([ord("z")], dtype=torch.int32, device="cuda"),
        torch.tensor([1], dtype=torch.int32, device="cuda"),
        draft_step=0,
    )
    decoder.execute_draft_batch(
        torch.zeros((1, _VOCAB), device="cuda", dtype=torch.float32), draft_step=0
    )
    torch.cuda.synchronize()
    assert decoder.is_draft_terminated[0] is False

    # Reusing slot 0 via matcher_init clears any stale draft state.
    decoder.is_draft_terminated[0] = True
    decoder.num_advanced_draft_tokens[0] = 2
    batch2 = ScheduledRequests()
    batch2.context_requests_last_chunk = [_capturable_req(101, slot=0, pattern="xy")]
    decoder.add_batch(batch2, runtime_draft_len=1)
    ctx_logits2 = torch.zeros((1, _VOCAB), device="cuda", dtype=torch.float32)
    decoder.execute(ctx_logits2)
    torch.cuda.synchronize()
    assert decoder.is_draft_terminated[0] is False
    assert decoder.num_advanced_draft_tokens[0] == 0
    assert _unmasked_tokens(ctx_logits2[0]) == {ord("x")}

    batch2_gen = ScheduledRequests()
    batch2_gen.generation_requests = [
        _capturable_req(
            101, slot=0, pattern="xy", is_gen=True, last_token=ord("x"), draft_tokens=[ord("y")]
        )
    ]
    decoder.add_batch(batch2_gen, runtime_draft_len=1)
    gen_logits2 = torch.zeros((2, _VOCAB), device="cuda", dtype=torch.float32)
    decoder.execute(gen_logits2)
    torch.cuda.synchronize()
    assert _unmasked_tokens(gen_logits2[0]) == {ord("y")}


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", _BACKENDS)
def test_init_disagg_gen_requests_resets_draft_slot_state(backend: str) -> None:
    """Disaggregated generation-only first iteration resets stale draft counters on slot reuse."""
    from tensorrt_llm._torch.pyexecutor.grammar_matcher import XGrammarMatcherFactory

    factory_cls = XGrammarMatcherFactory if backend == "xgrammar" else LLGuidanceMatcherFactory
    decoder = object.__new__(GuidedDecoder)
    decoder.grammar_matcher_factory = factory_cls(_byte_vocab_config(backend), _VOCAB)
    decoder.grammar_matchers = [None] * 4
    decoder.num_advanced_tokens = [0] * 4
    decoder.num_advanced_draft_tokens = [3, 0, 0, 0]
    decoder.is_draft_terminated = [True, False, False, False]

    req = GuidedRequest(
        request_id=200,
        seq_slot=0,
        guided_decoding_params=_regex("ab"),
        new_token=ord("a"),
        draft_tokens=[],
        is_generation_only_first_iteration=True,
    )
    decoder._init_disagg_gen_requests(
        GuidedRequests([req], num_contexts=0, num_generations=1, max_num_draft_tokens=1)
    )
    assert decoder.is_draft_terminated[0] is False
    assert decoder.num_advanced_draft_tokens[0] == 0
    assert decoder.grammar_matchers[0] is not None
