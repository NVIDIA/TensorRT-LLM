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
"""Grammar jump-forward drafts for SA speculative decoding under JSON guided decoding.

The host-side tests drive ``JumpForwardDrafter`` with a target that always writes a fixed answer and a greedy
verification, so the drafts, the committed tokens and the number of verification steps are exact. The GPU tests check
that ``CapturableGuidedDecoder.propose_jump_forward`` replaces only the rows the grammar forces, eagerly and in a
replayed CUDA graph.
"""

import json
import threading

import pytest
import torch
import xgrammar

from tensorrt_llm._torch.pyexecutor.guided_decoder import (
    CapturableGuidedDecoder,
    GuidedRequest,
    GuidedRequests,
)
from tensorrt_llm._torch.speculative.grammar_jump_forward import JumpForwardDrafter
from tensorrt_llm.bindings.executor import GuidedDecodingParams
from tensorrt_llm.llmapi.llm_args import GuidedDecodingConfig

# A raw vocabulary of single characters: every string tokenizes one character per token.
VOCAB = ["<eos>"] + [chr(c) for c in range(32, 127)] + ["\n"]
TOK = {text: i for i, text in enumerate(VOCAB)}
EOS = TOK["<eos>"]
VOCAB_PADDED = 128

SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city", "days"],
        "additionalProperties": False,
    }
)


def _encode(text: str) -> list[int]:
    return [TOK[c] for c in text]


def _compiler() -> xgrammar.GrammarCompiler:
    info = xgrammar.TokenizerInfo(
        VOCAB, vocab_type=xgrammar.VocabType.RAW, vocab_size=VOCAB_PADDED, stop_token_ids=[EOS]
    )
    return xgrammar.GrammarCompiler(info)


def _params(guide_type=GuidedDecodingParams.GuideType.JSON_SCHEMA, guide=SCHEMA):
    return GuidedDecodingParams(guide_type=guide_type, guide=guide)


def _decode(
    drafter: JumpForwardDrafter,
    answer: str,
    draft_len: int = 8,
    params=None,
    steps_without_drafts=frozenset(),
):
    """Greedy verification of a target that writes ``answer`` and then EOS.

    The steps in ``steps_without_drafts`` propose with ``draft_len`` 0, as at a zero runtime draft length.

    Returns the committed tokens, the number of verification steps, and the drafts proposed after each step.
    """
    params = params or _params()
    truth = _encode(answer) + [EOS]
    context = GuidedRequest(
        guided_decoding_params=params,
        request_id=1,
        seq_slot=0,
        is_context_init_state=True,
        is_last_context_chunk=True,
    )
    drafts = drafter.propose([context], [truth[0]], [1], draft_len)[0]
    proposals = [drafts]
    committed = []
    sampled = truth[0]
    pos = 1
    steps = 0
    while sampled != EOS:
        num_drafts = 0
        while (
            num_drafts < len(drafts)
            and pos + num_drafts < len(truth)
            and drafts[num_drafts] == truth[pos + num_drafts]
        ):
            num_drafts += 1
        request = GuidedRequest(
            guided_decoding_params=params,
            request_id=1,
            seq_slot=0,
            is_generation_in_progress_state=True,
            new_token=sampled,
            draft_tokens=drafts + [EOS] * (draft_len - len(drafts)),
        )
        committed += [sampled] + drafts[:num_drafts]
        sampled = truth[pos + num_drafts]
        pos += num_drafts + 1
        steps += 1
        width = 0 if steps in steps_without_drafts else draft_len
        drafts = drafter.propose([request], [sampled], [num_drafts + 1], width)[0]
        proposals.append(drafts)
    return committed + [sampled], steps, proposals


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "answer, forced",
    [
        ('{"city": "Paris", "days": 3}', ', "days": '),
        ('{"city":"Paris","days":3}', ',"days":'),
        ('{\n  "city": "Paris",\n  "days": 3\n}', ',\n  "days": '),
    ],
    ids=["compact_spaced", "compact", "indent2"],
)
def test_drafts_the_tokens_the_grammar_forces(answer: str, forced: str) -> None:
    drafter = JumpForwardDrafter(_compiler(), _encode)
    committed, steps, proposals = _decode(drafter, answer)

    # Drafts never change the answer, they only save verification steps: at least half of them here.
    assert committed == _encode(answer) + [EOS]
    assert 2 * steps <= len(answer)
    # After the first value the drafter proposes the separator and the next key in the model's own style.
    assert _encode(forced)[:8] in proposals


@pytest.mark.cpu_only
def test_styles_the_model_leaves_stop_drafting() -> None:
    drafter = JumpForwardDrafter(_compiler(), _encode)
    _, _, proposals = _decode(drafter, '{\n  "city": "Paris",\n  "days": 3\n}')
    # The compact styles are dropped at the newline, so no proposal is a compact separator.
    assert _encode(', "days": ')[:8] not in proposals
    assert _encode(',"days":')[:8] not in proposals


@pytest.mark.cpu_only
def test_steps_without_drafts_keep_the_grammar_state() -> None:
    """A zero runtime draft length proposes nothing, but the drafter still follows the committed tokens."""
    drafter = JumpForwardDrafter(_compiler(), _encode)
    answer = '{"city": "Paris", "days": 3}'
    committed, _, proposals = _decode(drafter, answer, steps_without_drafts={1, 2, 3, 5})
    assert committed == _encode(answer) + [EOS]
    assert not any(proposals[step] for step in (1, 2, 3, 5))
    assert _encode(', "days": ')[:8] in proposals


@pytest.mark.cpu_only
def test_requests_that_start_without_drafts_compile_nothing() -> None:
    """With drafting off (for example above the batch-size cutoff), new requests queue no grammar compiles."""
    compiler = _compiler()
    schemas = []

    class CountingCompiler:
        def compile_json_schema(self, schema, **kwargs):
            schemas.append(schema)
            return compiler.compile_json_schema(schema, **kwargs)

    drafter = JumpForwardDrafter(CountingCompiler(), _encode)
    try:
        answer = '{"city": "Paris", "days": 3}'
        committed, steps, proposals = _decode(drafter, answer, draft_len=0)
        assert committed == _encode(answer) + [EOS]
        assert steps == len(answer)
        assert not any(proposals)
        assert drafter.num_requests == 0
        drafter._compile_pool.shutdown(wait=True)
        assert schemas == []
    finally:
        drafter.shutdown()


@pytest.mark.cpu_only
def test_drafts_after_shutdown() -> None:
    """The executor shuts the drafter down when it releases its resources after KV cache estimation, then serves.

    A compile still queued at shutdown is cancelled; the request that waits for it and its cache entry go with it.
    """
    drafter = JumpForwardDrafter(_compiler(), _encode)
    gate = threading.Event()
    try:
        # Both compile threads wait on the gate, so the schema's compile stays queued.
        for _ in range(2):
            drafter._compile_pool.submit(gate.wait)
        context = GuidedRequest(
            guided_decoding_params=_params(),
            request_id=1,
            seq_slot=0,
            is_context_init_state=True,
            is_last_context_chunk=True,
        )
        drafter.propose([context], [TOK["{"]], [1], 8)
        assert drafter.num_requests == 1
        queued = drafter._grammar_cache[SCHEMA]

        drafter.shutdown()
        gate.set()
        assert queued.cancelled()
        assert drafter.num_requests == 0

        answer = '{"city": "Paris", "days": 3}'
        committed, steps, proposals = _decode(drafter, answer)
        assert committed == _encode(answer) + [EOS]
        assert 2 * steps <= len(answer)
        assert _encode(', "days": ')[:8] in proposals
    finally:
        gate.set()
        drafter.shutdown()


@pytest.mark.cpu_only
def test_without_drafts_every_token_takes_a_step() -> None:
    drafter = JumpForwardDrafter(_compiler(), _encode, styles=())
    answer = '{"city": "Paris", "days": 3}'
    committed, steps, proposals = _decode(drafter, answer)
    assert committed == _encode(answer) + [EOS]
    assert steps == len(answer)
    assert not any(proposals)


@pytest.mark.cpu_only
def test_waits_for_the_grammars_at_the_ready_step() -> None:
    """Drafts must not depend on how fast a rank compiles, so the drafter waits at a fixed step."""
    compiler = _compiler()
    started, waiting, release = threading.Event(), threading.Event(), threading.Event()

    class GatedCompiler:
        def compile_json_schema(self, *args, **kwargs):
            started.set()
            assert release.wait(30)
            return compiler.compile_json_schema(*args, **kwargs)

    class SignalingFuture:
        """Signals when the drafter starts waiting for the grammars."""

        def __init__(self, future):
            self._future = future

        def result(self):
            waiting.set()
            return self._future.result()

    drafter = JumpForwardDrafter(GatedCompiler(), _encode, ready_at_step=1)
    context = GuidedRequest(
        guided_decoding_params=_params(),
        request_id=1,
        seq_slot=0,
        is_context_init_state=True,
        is_last_context_chunk=True,
    )
    assert drafter.propose([context], [TOK["{"]], [1], 8) == [[]]
    assert started.wait(30)
    state = drafter._states[1]
    state.grammars = SignalingFuture(state.grammars)
    step = GuidedRequest(
        guided_decoding_params=_params(),
        request_id=1,
        seq_slot=0,
        is_generation_in_progress_state=True,
        new_token=TOK["{"],
        draft_tokens=[EOS] * 8,
    )
    result = []
    worker = threading.Thread(
        target=lambda: result.append(drafter.propose([step], [TOK['"']], [1], 8))
    )
    try:
        worker.start()
        # The compile stays blocked until the ready step is waiting for it; the step then drafts.
        assert waiting.wait(30)
        assert worker.is_alive() and not result
        release.set()
        worker.join(30)
        assert result == [[_encode('city": "')]]
    finally:
        release.set()
        worker.join(30)
        drafter.shutdown()


@pytest.mark.cpu_only
def test_forced_bytes_inside_a_character_draft_nothing() -> None:
    """Forced bytes that start inside a multi-byte character are no text to draft (xgrammar 0.2.8 raises there)."""
    lead, cont = len(VOCAB), len(VOCAB) + 1  # the two bytes of "é"
    info = xgrammar.TokenizerInfo(
        VOCAB + [b"\xc3", b"\xa9"],
        vocab_type=xgrammar.VocabType.RAW,
        vocab_size=VOCAB_PADDED,
        stop_token_ids=[EOS],
    )
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"\u00e9\u00e9": {"type": "integer"}},
            "required": ["\u00e9\u00e9"],
            "additionalProperties": False,
        }
    )

    def encode(text: str) -> list[int]:
        return [t for c in text for t in ([lead, cont] if c == "\u00e9" else [TOK[c]])]

    drafter = JumpForwardDrafter(xgrammar.GrammarCompiler(info), encode, ready_at_step=1)
    params = _params(guide=schema)

    def step(new_token: int, sampled: int) -> list[int]:
        request = GuidedRequest(
            guided_decoding_params=params,
            request_id=1,
            seq_slot=0,
            is_generation_in_progress_state=True,
            new_token=new_token,
            draft_tokens=[EOS] * 8,
        )
        return drafter.propose([request], [sampled], [1], 8)[0]

    context = GuidedRequest(
        guided_decoding_params=params,
        request_id=1,
        seq_slot=0,
        is_context_init_state=True,
        is_last_context_chunk=True,
    )
    assert drafter.propose([context], [TOK["{"]], [1], 8) == [[]]
    assert step(TOK["{"], TOK['"']) == encode('\u00e9\u00e9": ')
    # The target rejects the drafts and samples the first byte of the key.
    assert step(TOK['"'], lead) == []
    # The shadow matchers kept their state: after the whole character the rest of the key is forced.
    assert step(lead, cont) == encode('\u00e9": ')
    drafter.shutdown()


@pytest.mark.cpu_only
def test_requests_without_a_json_guide_keep_their_drafts() -> None:
    drafter = JumpForwardDrafter(_compiler(), _encode)
    regex = _params(GuidedDecodingParams.GuideType.REGEX, "[a-z]+")
    requests = [
        GuidedRequest(
            guided_decoding_params=regex,
            request_id=1,
            seq_slot=0,
            is_context_init_state=True,
            is_last_context_chunk=True,
        ),
        GuidedRequest(request_id=2, seq_slot=1, is_generation_in_progress_state=True),
    ]
    assert drafter.propose(requests, [TOK["a"], TOK["a"]], [1, 1], 8) == [[], []]
    assert drafter.num_requests == 0


@pytest.mark.cpu_only
def test_any_json_guide_follows_an_object() -> None:
    drafter = JumpForwardDrafter(_compiler(), _encode)
    answer = '{"a": [1, 2]}'
    committed, _, proposals = _decode(
        drafter, answer, params=GuidedDecodingParams(guide_type=GuidedDecodingParams.GuideType.JSON)
    )
    assert committed == _encode(answer) + [EOS]
    # After the first key the object grammar forces the key separator.
    assert _encode(": ") in proposals


# ---------------------------------------------------------------------------------------------------- GPU


K = 4


def _decoder() -> CapturableGuidedDecoder:
    config = GuidedDecodingConfig(
        backend=GuidedDecodingConfig.GuidedDecodingBackend.XGRAMMAR,
        encoded_vocab=VOCAB,
        stop_token_ids=[EOS],
    )
    decoder = CapturableGuidedDecoder(
        config, max_num_sequences=2, vocab_size_padded=VOCAB_PADDED, max_num_draft_tokens=K
    )
    assert decoder.enable_jump_forward(_encode)
    return decoder


def _set_batch(decoder: CapturableGuidedDecoder, requests: list[GuidedRequest]) -> None:
    decoder.requests_hostfunc = GuidedRequests(
        requests,
        num_contexts=sum(r.is_context_init_state for r in requests),
        num_generations=sum(r.is_generation_in_progress_state for r in requests),
        max_num_draft_tokens=K,
    )
    decoder.active = True


def _steps():
    """A guided row writing ``{"c`` next to an unguided row, as (requests, accepted, num_accepted) per step."""
    guided = dict(guided_decoding_params=_params(), request_id=1, seq_slot=0)
    unguided = dict(request_id=2, seq_slot=1)
    pad = [EOS] * K
    return [
        (
            [
                GuidedRequest(**guided, is_context_init_state=True, is_last_context_chunk=True),
                GuidedRequest(**unguided, is_generation_in_progress_state=True),
            ],
            [[TOK["{"]] + pad, [TOK["x"]] + pad],
            [1, 1],
        ),
        (
            [
                GuidedRequest(
                    **guided,
                    is_generation_in_progress_state=True,
                    new_token=TOK["{"],
                    draft_tokens=pad,
                ),
                GuidedRequest(**unguided, is_generation_in_progress_state=True),
            ],
            [[TOK['"']] + pad, [TOK["x"]] + pad],
            [1, 1],
        ),
        (
            [
                GuidedRequest(
                    **guided,
                    is_generation_in_progress_state=True,
                    new_token=TOK['"'],
                    draft_tokens=pad,
                ),
                GuidedRequest(**unguided, is_generation_in_progress_state=True),
            ],
            [[TOK["c"]] + pad, [TOK["x"]] + pad],
            [1, 1],
        ),
    ]


SA_DRAFT = 7  # what the suffix automaton drafted, in every position
# Per step of ``_steps``, the drafts of the guided row: the grammar needs two generation steps before it drafts,
# then after `{"c` the schema forces `ity": "`, of which the drafts hold the first K tokens.
GUIDED_DRAFTS = [[SA_DRAFT] * K, [SA_DRAFT] * K, _encode('ity": "')[:K]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="host functions run on a CUDA stream")
@pytest.mark.threadleak(enabled=False)
def test_replaces_only_the_rows_the_grammar_forces() -> None:
    decoder = _decoder()
    for (requests, accepted, num_accepted), guided_drafts in zip(_steps(), GUIDED_DRAFTS):
        _set_batch(decoder, requests)
        drafts = torch.full((2, K), SA_DRAFT, dtype=torch.int32, device="cuda")
        decoder.propose_jump_forward(
            drafts,
            torch.tensor(accepted, dtype=torch.int32, device="cuda"),
            torch.tensor(num_accepted, dtype=torch.int32, device="cuda"),
        )
        torch.cuda.synchronize()
        assert drafts[0].tolist() == guided_drafts
        assert drafts[1].tolist() == [SA_DRAFT] * K
    decoder.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="host functions run on a CUDA stream")
@pytest.mark.threadleak(enabled=False)
def test_steps_without_drafts_run_the_drafter() -> None:
    """At a zero runtime draft length the host function still runs, so the drafter follows the committed tokens."""
    decoder = _decoder()
    for index, (requests, accepted, num_accepted) in enumerate(_steps()):
        _set_batch(decoder, requests)
        width = 0 if index == 1 else K
        drafts = torch.full((2, width), SA_DRAFT, dtype=torch.int32, device="cuda")
        decoder.propose_jump_forward(
            drafts,
            torch.tensor([row[: width + 1] for row in accepted], dtype=torch.int32, device="cuda"),
            torch.tensor(num_accepted, dtype=torch.int32, device="cuda"),
        )
        torch.cuda.synchronize()
    assert drafts[0].tolist() == GUIDED_DRAFTS[-1]
    assert drafts[1].tolist() == [SA_DRAFT] * K
    decoder.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="host functions run on a CUDA stream")
@pytest.mark.threadleak(enabled=False)
def test_replays_in_a_cuda_graph() -> None:
    decoder = _decoder()
    drafts = torch.full((2, K), SA_DRAFT, dtype=torch.int32, device="cuda")
    accepted = torch.zeros(2, K + 1, dtype=torch.int32, device="cuda")
    num_accepted = torch.ones(2, dtype=torch.int32, device="cuda")
    steps = _steps()

    _set_batch(decoder, steps[0][0])
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        decoder.propose_jump_forward(drafts, accepted, num_accepted)

    for (requests, accepted_rows, counts), guided_drafts in zip(steps, GUIDED_DRAFTS):
        _set_batch(decoder, requests)
        drafts.fill_(SA_DRAFT)
        accepted.copy_(torch.tensor(accepted_rows, dtype=torch.int32))
        num_accepted.copy_(torch.tensor(counts, dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        assert drafts[0].tolist() == guided_drafts
        assert drafts[1].tolist() == [SA_DRAFT] * K
    decoder.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.threadleak(enabled=False)
def test_close_stops_the_compile_threads() -> None:
    decoder = _decoder()
    pool = decoder.jump_forward.drafter._compile_pool
    decoder.close()
    with pytest.raises(RuntimeError):
        pool.submit(lambda: None)
