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


def _decode(drafter: JumpForwardDrafter, answer: str, draft_len: int = 8, params=None):
    """Greedy verification of a target that writes ``answer`` and then EOS.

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
        drafts = drafter.propose([request], [sampled], [num_drafts + 1], draft_len)[0]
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
    started, release = threading.Event(), threading.Event()

    class GatedCompiler:
        def compile_json_schema(self, *args, **kwargs):
            started.set()
            assert release.wait(30)
            return compiler.compile_json_schema(*args, **kwargs)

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
    step = GuidedRequest(
        guided_decoding_params=_params(),
        request_id=1,
        seq_slot=0,
        is_generation_in_progress_state=True,
        new_token=TOK["{"],
        draft_tokens=[EOS] * 8,
    )
    # The compile is still blocked when the ready step starts; the step waits for it and drafts.
    timer = threading.Timer(0.1, release.set)
    timer.start()
    try:
        assert drafter.propose([step], [TOK['"']], [1], 8) == [_encode('city": "')]
    finally:
        timer.cancel()
        release.set()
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
    committed, _, _ = _decode(
        drafter, answer, params=GuidedDecodingParams(guide_type=GuidedDecodingParams.GuideType.JSON)
    )
    assert committed == _encode(answer) + [EOS]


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="host functions run on a CUDA stream")
@pytest.mark.threadleak(enabled=False)
def test_replaces_only_the_rows_the_grammar_forces() -> None:
    decoder = _decoder()
    for requests, accepted, num_accepted in _steps():
        _set_batch(decoder, requests)
        drafts = torch.full((2, K), SA_DRAFT, dtype=torch.int32, device="cuda")
        decoder.propose_jump_forward(
            drafts,
            torch.tensor(accepted, dtype=torch.int32, device="cuda"),
            torch.tensor(num_accepted, dtype=torch.int32, device="cuda"),
        )
        torch.cuda.synchronize()
    # After `{"c` the schema forces `ity": "`; the drafts hold its first K tokens.
    assert drafts[0].tolist() == _encode('ity": "')[:K]
    assert drafts[1].tolist() == [SA_DRAFT] * K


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

    for requests, accepted_rows, counts in steps:
        _set_batch(decoder, requests)
        drafts.fill_(SA_DRAFT)
        accepted.copy_(torch.tensor(accepted_rows, dtype=torch.int32))
        num_accepted.copy_(torch.tensor(counts, dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
    assert drafts[0].tolist() == _encode('ity": "')[:K]
    assert drafts[1].tolist() == [SA_DRAFT] * K
