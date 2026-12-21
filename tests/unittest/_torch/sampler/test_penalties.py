# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import itertools
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from utils.util import assert_no_cuda_sync

from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm._torch.pyexecutor.request_utils import (
    merge_helix_requests,
    merge_requests_to_llm_requests,
)
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import Fusions
from tensorrt_llm._torch.pyexecutor.sampler.penalties import (
    PenaltyHandler,
    PenaltyState,
    _unpack_prompt_mask,
    seed_prompt,
)
from tensorrt_llm._torch.speculative.interface import SpecMetadata
from tensorrt_llm.bindings import SamplingConfig
from tensorrt_llm.bindings import executor as tllme
from tensorrt_llm.sampling_params import SamplingParams

apply_batched_occurrence_penalties = Fusions.apply_batched_occurrence_penalties
update_occurrence_workspace = Fusions.update_occurrence_workspace


@pytest.fixture(autouse=True)
def _dynamo_recompile_headroom():
    """Recompile headroom for the fullgraph=True penalty op.

    These cases sweep tensor shapes/dtypes, so the op legitimately builds one graph per shape
    -- more than the default recompile_limit (8). A served model has fixed shapes; raising the
    limit only here avoids tripping fullgraph's hard-fail without touching production.
    """
    import torch._dynamo

    with torch._dynamo.config.patch(recompile_limit=128):
        yield


def _col(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device="cuda").view(-1, 1)


def _dense_penalty_reference(
    logits: torch.Tensor,
    counts: torch.Tensor,
    presence: torch.Tensor | None,
    rep: torch.Tensor,
    pre: torch.Tensor,
    freq: torch.Tensor,
    temp: torch.Tensor,
) -> torch.Tensor:
    """Dense post-temperature reference for ``apply_batched_occurrence_penalties``.

    Follows the TorchSampler order: repetition where the token is present anywhere
    (``counts > 0`` or the prefix mask), then presence + frequency where counted
    (``counts > 0``), followed by temperature division in the sampling strategy.
    ``rep/pre/freq/temp`` are per-row ``[A, 1]`` tensors.
    """
    penalized = logits.float()
    present = counts > 0
    if presence is not None:
        present = present | (presence > 0)
    penalized = torch.where(
        present,
        torch.where(penalized < 0, penalized * rep, penalized / rep),
        penalized,
    )
    counts_f = counts.to(torch.float32)
    sub = torch.where(counts > 0, pre + freq * counts_f, penalized.new_zeros(()))
    return (penalized - sub) / temp


def _dense_presence_prefix(counts: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
    prefix = torch.zeros(
        presence.size(0),
        presence.size(1),
        dtype=torch.bool,
        device=presence.device,
    )
    prefix_slots, prefix_tokens = torch.nonzero(presence, as_tuple=True)
    empty = torch.empty(0, dtype=torch.int64, device=presence.device)
    update_occurrence_workspace(
        counts,
        prefix,
        empty,
        empty,
        prefix_slots,
        prefix_tokens,
    )
    return prefix


@pytest.mark.parametrize(
    "name,rep,pre,freq,temp,use_prefix",
    [
        # repetition only, exercises the sign branch (>1, <1) at temp=1
        ("repetition", [1.3, 2.0, 0.7], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], False),
        # presence only
        ("presence", [1.0, 1.0], [0.5, 1.5], [0.0, 0.0], [1.0, 1.0], False),
        # frequency only (counts > 1 -> proportional)
        ("frequency", [1.0, 1.0], [0.0, 0.0], [0.4, 0.9], [1.0, 1.0], False),
        # combined with temperature != 1 (exercises penalty-before-temperature order)
        (
            "combined_temp",
            [1.2, 0.8, 1.5],
            [0.3, 0.0, 0.7],
            [0.2, 0.5, 0.0],
            [0.7, 1.3, 2.0],
            False,
        ),
        # ignored-prompt-prefix mask affects repetition only, not presence/frequency
        ("prefix", [1.4, 1.1, 0.9], [0.4, 0.6, 0.2], [0.3, 0.1, 0.5], [1.0, 0.8, 1.6], True),
    ],
)
@pytest.mark.parametrize("num_steps", [1, 3], ids=["regular", "speculative"])
def test_penalties_match_dense_logits_reference(
    name: str,
    rep: list[float],
    pre: list[float],
    freq: list[float],
    temp: list[float],
    use_prefix: bool,
    num_steps: int,
) -> None:
    # vocab=5000 is deliberately not a round power of two.
    A, V = len(rep), 5000
    gen = torch.Generator(device="cuda").manual_seed(sum(name.encode()) + num_steps)
    logits = torch.randn(A * num_steps, V, device="cuda", generator=gen) * 5.0
    counts = torch.randint(0, 4, (A, V), dtype=torch.int32, device="cuda", generator=gen)
    presence = (
        torch.randint(0, 2, (A, V), dtype=torch.int32, device="cuda", generator=gen)
        if use_prefix
        else None
    )
    presence_prefix = _dense_presence_prefix(counts, presence) if presence is not None else None
    rep_t, pre_t, freq_t, temp_t = _col(rep), _col(pre), _col(freq), _col(temp)
    slots = torch.arange(A, dtype=torch.int64, device="cuda")
    row_slots = slots.repeat_interleave(num_steps)

    got = logits.clone()
    apply_batched_occurrence_penalties(
        got,
        counts,
        presence_prefix,
        torch.ones(A, dtype=torch.bool, device="cuda"),
        torch.zeros(A, dtype=torch.bool, device="cuda"),
        torch.zeros(1, A, 1, dtype=torch.int32, device="cuda"),
        slots,
        torch.arange(0, A * num_steps, num_steps, dtype=torch.int32, device="cuda"),
        torch.full((A,), num_steps, dtype=torch.int32, device="cuda"),
        rep_t.squeeze(1),
        pre_t.squeeze(1),
        freq_t.squeeze(1),
    )
    row_presence = presence[row_slots] if presence is not None else None
    ref = _dense_penalty_reference(
        logits,
        counts[row_slots],
        row_presence,
        rep_t[row_slots],
        pre_t[row_slots],
        freq_t[row_slots],
        temp_t[row_slots],
    )
    # the kernel is pre-temperature-division; divide by temp to compare to the final value.
    torch.testing.assert_close(got / temp_t[row_slots], ref, rtol=1e-4, atol=1e-4)


def test_penalties_indirect_indexing_bf16() -> None:
    # Permuted request offsets and sequence slots penalize a subset of logits rows, with
    # repeated slot mappings. Other rows must stay untouched. bfloat16 also covers the
    # fp32-compute -> bf16-store cast path.
    gen = torch.Generator(device="cuda").manual_seed(3)
    num_slots, num_rows, vocab = 5, 10, 3000
    logits = (torch.randn(num_rows, vocab, device="cuda", generator=gen) * 3).to(torch.bfloat16)
    orig = logits.clone()
    counts = torch.randint(
        0, 4, (num_slots, vocab), dtype=torch.int32, device="cuda", generator=gen
    )
    rep = torch.empty(num_slots, device="cuda").uniform_(0.7, 1.6, generator=gen)
    pre = torch.empty(num_slots, device="cuda").uniform_(0.0, 0.6, generator=gen)
    freq = torch.empty(num_slots, device="cuda").uniform_(0.0, 0.4, generator=gen)
    temp = torch.empty(num_slots, device="cuda").uniform_(0.6, 1.4, generator=gen)
    # Explicitly exercise permuted rows and repeated slot mappings.
    active_rows = torch.tensor([8, 1, 6, 3, 9, 0, 5], dtype=torch.int64, device="cuda")
    row_slots = torch.tensor([4, 1, 4, 0, 2, 1, 3], dtype=torch.int64, device="cuda")

    active = torch.ones(num_slots, dtype=torch.bool, device="cuda")
    active[1] = False
    apply_batched_occurrence_penalties(
        logits,
        counts,
        None,
        active,
        torch.zeros(num_slots, dtype=torch.bool, device="cuda"),
        torch.zeros(1, num_slots, 1, dtype=torch.int32, device="cuda"),
        row_slots,
        active_rows.to(torch.int32),
        torch.ones(active_rows.numel(), dtype=torch.int32, device="cuda"),
        rep,
        pre,
        freq,
    )

    active_row_mask = active[row_slots]
    active_slots = row_slots[active_row_mask]
    ref = _dense_penalty_reference(
        orig[active_rows[active_row_mask]],
        counts[active_slots],
        None,
        rep[active_slots].view(-1, 1),
        pre[active_slots].view(-1, 1),
        freq[active_slots].view(-1, 1),
        temp[active_slots].view(-1, 1),
    )
    expected = orig[active_rows].clone()
    active_temperature = temp[active_slots].view(-1, 1)
    # Recover the pre-temperature op output, then match its fp32-compute -> bf16-store
    # boundary. This keeps the tolerance about the op's fp32 math, not bf16 rounding.
    expected[active_row_mask] = (ref * active_temperature).to(torch.bfloat16)
    torch.testing.assert_close(logits[active_rows], expected, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(
        logits[active_rows[~active_row_mask]],
        orig[active_rows[~active_row_mask]],
        rtol=0,
        atol=0,
    )
    untouched = torch.ones(num_rows, dtype=torch.bool, device="cuda")
    untouched[active_rows] = False
    torch.testing.assert_close(logits[untouched], orig[untouched], rtol=0, atol=0)


def test_prefix_marking_matches_dense_logits_reference() -> None:
    vocab = 70
    counts = torch.zeros(1, vocab, dtype=torch.int32, device="cuda")
    presence_prefix = torch.zeros(1, vocab, dtype=torch.bool, device="cuda")

    counted_tokens = torch.tensor([31, 31, 45], dtype=torch.int64, device="cuda")
    prefix_tokens = torch.tensor([0, 31, 31, 32, 63, 69], dtype=torch.int64, device="cuda")
    counted_slots = torch.zeros_like(counted_tokens)
    prefix_slots = torch.zeros_like(prefix_tokens)
    update_occurrence_workspace(
        counts,
        presence_prefix,
        counted_slots,
        counted_tokens,
        prefix_slots,
        prefix_tokens,
    )

    logits = torch.linspace(-7.0, 7.0, vocab, device="cuda").view(1, -1)
    original = logits.clone()
    apply_batched_occurrence_penalties(
        logits,
        counts,
        presence_prefix,
        torch.ones(1, dtype=torch.bool, device="cuda"),
        torch.zeros(1, dtype=torch.bool, device="cuda"),
        torch.zeros(1, 1, 1, dtype=torch.int32, device="cuda"),
        torch.zeros(1, dtype=torch.int64, device="cuda"),
        torch.zeros(1, dtype=torch.int32, device="cuda"),
        torch.ones(1, dtype=torch.int32, device="cuda"),
        torch.tensor([1.2], device="cuda"),
        torch.tensor([0.4], device="cuda"),
        torch.tensor([0.3], device="cuda"),
    )

    dense_prefix = torch.zeros_like(counts)
    dense_prefix[0, torch.unique(prefix_tokens)] = 1
    expected = _dense_penalty_reference(
        original,
        counts,
        dense_prefix,
        torch.tensor([[1.2]], device="cuda"),
        torch.tensor([[0.4]], device="cuda"),
        torch.tensor([[0.3]], device="cuda"),
        torch.ones(1, 1, device="cuda"),
    )
    assert presence_prefix.shape == (1, vocab)
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)


def test_penalty_op_does_not_latch_pending_token() -> None:
    """The penalty op must not write ``has_previous_token``.

    The op reads the flag to decide whether to fold the pending ``new_tokens`` token
    into ``counts``; it must never write it (the host re-arms the flag after the op).
    Here the flag is False with a stale token far up the vocab: nothing may be folded,
    the flag must stay False, and the logits must be untouched.
    """
    vocab = 3000
    stale_token = 2500  # a stale pending token far up the vocab
    has_previous_token = torch.zeros(1, dtype=torch.bool, device="cuda")
    new_tokens = torch.zeros(1, 1, 1, dtype=torch.int32, device="cuda")
    new_tokens[0, 0, 0] = stale_token
    counts = torch.zeros(1, vocab, dtype=torch.int32, device="cuda")
    logits = torch.linspace(-4.0, 4.0, steps=vocab, device="cuda").view(1, vocab)
    original = logits.clone()

    apply_batched_occurrence_penalties(
        logits,
        counts,
        None,
        torch.ones(1, dtype=torch.bool, device="cuda"),
        has_previous_token,
        new_tokens,
        torch.zeros(1, dtype=torch.int64, device="cuda"),
        torch.zeros(1, dtype=torch.int32, device="cuda"),
        torch.ones(1, dtype=torch.int32, device="cuda"),
        torch.tensor([1.5], device="cuda"),
        torch.tensor([0.5], device="cuda"),
        torch.tensor([0.4], device="cuda"),
    )

    # Deterministic: the penalty op must leave the latch untouched (host re-arms it).
    assert not bool(has_previous_token.item())
    # With has_previous_token False and counts all zero, no penalty may be applied; the
    # stale token in particular must not be folded (would perturb logits[2500]).
    torch.testing.assert_close(logits, original, rtol=0, atol=0)


def _make_handler_request(
    *,
    slot: int,
    tokens: list[int],
    prompt_ignore_length: int = 0,
    beam_width: int = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        sampling_config=SimpleNamespace(
            repetition_penalty=1.2,
            presence_penalty=0.4,
            frequency_penalty=0.3,
            temperature=1.0,
            prompt_ignore_length=prompt_ignore_length,
            beam_width=beam_width,
            beam_width_array=None,
        ),
        orig_prompt_len=len(tokens),
        py_orig_prompt_len=len(tokens),
        py_seq_slot=slot,
        py_return_log_probs=False,
        get_tokens=lambda _beam_idx: tokens,
    )


def _admit(handler: PenaltyHandler, request: SimpleNamespace, slot: int) -> None:
    """Admit one request, mirroring TorchSampler.setup_sampler_step.

    ``prepare_for_new_request`` only accumulates on the host; the device buffers are
    written by the batched ``update_for_new_requests`` flush at the end of the step.
    """
    handler.prepare_for_new_request(request, slot=slot)
    handler.update_for_new_requests(
        new_seq_slots_cuda_long=torch.tensor([slot], dtype=torch.int64, device="cuda")
    )


def _apply_handler(
    handler: PenaltyHandler,
    request: SimpleNamespace,
    logits: torch.Tensor,
    num_steps: int,
    new_tokens: torch.Tensor,
) -> None:
    handler.apply(
        logits,
        [request],
        new_tokens=new_tokens,
        seq_slots=torch.tensor([request.py_seq_slot], dtype=torch.int64, device="cuda"),
        request_offsets=torch.zeros(1, dtype=torch.int32),
        request_num_steps=torch.tensor([num_steps], dtype=torch.int32),
    )


def test_handler_tracks_overlap_and_commits_speculative_tail() -> None:
    vocab = 16
    slot = 2
    handler = PenaltyHandler(
        max_num_sequences=3,
        max_beam_width=1,
        device="cuda",
    )
    history = [3]
    request = _make_handler_request(slot=slot, tokens=history)
    _admit(handler, request, slot)
    new_tokens = torch.zeros(3, 3, 1, dtype=torch.int32, device="cuda")

    # The first apply initializes the prompt and marks the first sampled token as
    # pending. The request's host history need not be updated before the next apply.
    _apply_handler(handler, request, torch.zeros(1, vocab, device="cuda"), 1, new_tokens)
    new_tokens[0, slot, 0] = 5
    overlap_logits = torch.linspace(-2.0, 2.0, vocab, device="cuda").view(1, vocab)
    overlap_original = overlap_logits.clone()
    _apply_handler(handler, request, overlap_logits, 1, new_tokens)
    overlap_counts = torch.bincount(torch.tensor([3, 5], device="cuda"), minlength=vocab).to(
        torch.int32
    )[None]
    overlap_expected = _dense_penalty_reference(
        overlap_original,
        overlap_counts,
        None,
        torch.full((1, 1), 1.2, device="cuda"),
        torch.full((1, 1), 0.4, device="cuda"),
        torch.full((1, 1), 0.3, device="cuda"),
        torch.ones(1, 1, device="cuda"),
    )
    torch.testing.assert_close(overlap_logits, overlap_expected, rtol=1e-4, atol=1e-4)

    # The next invocation is speculative. All rows use the same confirmed history;
    # the current draft window remains tentative until acceptance is resolved.
    history.extend([5, 6])
    new_tokens[0, slot, 0] = 6
    spec_logits = torch.linspace(-3.0, 3.0, steps=3 * vocab, device="cuda").view(3, vocab)
    spec_original = spec_logits.clone()
    _apply_handler(handler, request, spec_logits, 3, new_tokens)
    spec_counts = torch.bincount(torch.tensor(history, device="cuda"), minlength=vocab).to(
        torch.int32
    )[None]
    spec_expected = _dense_penalty_reference(
        spec_original,
        spec_counts.expand(3, -1),
        None,
        torch.full((3, 1), 1.2, device="cuda"),
        torch.full((3, 1), 0.4, device="cuda"),
        torch.full((3, 1), 0.3, device="cuda"),
        torch.ones(3, 1, device="cuda"),
    )
    torch.testing.assert_close(spec_logits, spec_expected, rtol=1e-4, atol=1e-4)

    # Sampler-side acceptance commits the complete finalized sequence. Deliberately
    # leave a different raw target token in the device buffer, as rejection sampling
    # can do; clearing the pending flag must prevent it from entering the workspace.
    history.extend([7, 8, 7])
    new_tokens[0, slot, 0] = 4
    handler.update_token_counts([(slot, [7, 8, 7])])
    logits = torch.linspace(-4.0, 4.0, steps=3 * vocab, device="cuda").view(3, vocab)
    original = logits.clone()
    _apply_handler(handler, request, logits, 3, new_tokens)

    expected_counts = torch.bincount(torch.tensor(history, device="cuda"), minlength=vocab).to(
        torch.int32
    )[None]
    expected = _dense_penalty_reference(
        original,
        expected_counts.expand(3, -1),
        None,
        torch.full((3, 1), 1.2, device="cuda"),
        torch.full((3, 1), 0.4, device="cuda"),
        torch.full((3, 1), 0.3, device="cuda"),
        torch.ones(3, 1, device="cuda"),
    )
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)


def test_regular_handler_slot_reuse_does_not_leak_penalties() -> None:
    vocab = 16
    handler = PenaltyHandler(
        max_num_sequences=1,
        max_beam_width=1,
        device="cuda",
    )
    new_tokens = torch.zeros(1, 1, 1, dtype=torch.int32, device="cuda")

    first = _make_handler_request(slot=0, tokens=[3, 3], prompt_ignore_length=1)
    _admit(handler, first, 0)
    _apply_handler(handler, first, torch.zeros(1, vocab, device="cuda"), 1, new_tokens)

    second = _make_handler_request(slot=0, tokens=[5])
    _admit(handler, second, 0)
    logits = torch.linspace(-2.0, 2.0, steps=vocab, device="cuda").view(1, vocab)
    original = logits.clone()
    _apply_handler(handler, second, logits, 1, new_tokens)

    expected_counts = torch.zeros(1, vocab, dtype=torch.int32, device="cuda")
    expected_counts[0, 5] = 1
    expected = _dense_penalty_reference(
        original,
        expected_counts,
        None,
        torch.full((1, 1), 1.2, device="cuda"),
        torch.full((1, 1), 0.4, device="cuda"),
        torch.full((1, 1), 0.3, device="cuda"),
        torch.ones(1, 1, device="cuda"),
    )
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "beam_tokens, prompt_len, stored_prompt_len, prompt_ignore_length",
    [
        # Disaggregated beam search: each beam received its own tokens, a token generated
        # twice counts twice, and ids outside the vocabulary (beam padding included) don't.
        ([[3, 3, 4, 5, 5, -1, -1], [3, 3, 4, 0, 15, 16, 0]], 3, 3, 1),
        # A Helix rank may hold none of the prompt.
        ([[5]], 0, 0, 0),
        ([[3, 4, -1, 16]], 2, 2, 0),
        # Recomputed: the stored prompt length grows over the generated tokens, but the
        # ignored prefix stays within the prompt as submitted.
        ([[3, 4, 5, 6]], 2, 4, 3),
    ],
    ids=["disagg-beams", "empty-prompt-slice", "all-out-of-vocab", "recomputed"],
)
def test_regular_handler_seeds_tokens_held_before_its_first_step(
    beam_tokens: list[list[int]],
    prompt_len: int,
    stored_prompt_len: int,
    prompt_ignore_length: int,
) -> None:
    """A request that reaches its slot already holding generated tokens counts them.

    The sampler counts only the tokens it samples. So the tokens received from a context
    server or generated before a pause are seeded with the prompt, per beam.
    """
    vocab, slot, num_beams = 16, 1, len(beam_tokens)
    handler = PenaltyHandler(max_num_sequences=2, max_beam_width=num_beams, device="cuda")
    request = _make_handler_request(
        slot=slot,
        tokens=beam_tokens[0],
        prompt_ignore_length=prompt_ignore_length,
        beam_width=num_beams,
    )
    reads: list[int] = []
    request.get_tokens = lambda beam: reads.append(beam) or beam_tokens[beam]
    ranges: list[tuple[int, int, int]] = []
    request.get_tokens_range = lambda beam, begin, end: (
        ranges.append((beam, begin, end)) or beam_tokens[beam][begin:end]
    )
    request.get_num_tokens = lambda beam: len(beam_tokens[beam])
    request.orig_prompt_len = prompt_len
    request.py_orig_prompt_len = stored_prompt_len
    _admit(handler, request, slot)

    beam_kwargs = {}
    if num_beams > 1:
        # Every beam continues itself.
        predecessors = torch.arange(num_beams, dtype=torch.int32, device="cuda")
        beam_kwargs = dict(
            request_num_beams=torch.tensor([num_beams], dtype=torch.int32),
            predecessor_beams=predecessors.expand(2, num_beams).contiguous(),
        )
    new_tokens = torch.zeros(1, 2, num_beams, dtype=torch.int32, device="cuda")

    def step() -> None:
        handler.apply(
            torch.zeros(num_beams, vocab, device="cuda"),
            [request],
            new_tokens=new_tokens,
            seq_slots=torch.tensor([slot], dtype=torch.int64, device="cuda"),
            request_offsets=torch.zeros(1, dtype=torch.int32),
            request_num_steps=torch.tensor([1], dtype=torch.int32),
            **beam_kwargs,
        )

    step()
    # Only beam 0's history is copied whole; the other beams copy their tail.
    assert reads == [0]
    assert ranges == [(beam, prompt_len, len(beam_tokens[beam])) for beam in range(1, num_beams)]
    ignored = min(prompt_ignore_length, prompt_len)
    expected_counts = torch.zeros(num_beams, vocab, dtype=torch.int32)
    for beam, tokens in enumerate(beam_tokens):
        for token in tokens[ignored:]:
            if 0 <= token < vocab:
                expected_counts[beam, token] += 1
    counts = handler.store.counts_cuda[slot * num_beams : (slot + 1) * num_beams]
    torch.testing.assert_close(counts.cpu(), expected_counts, rtol=0, atol=0)

    # The next step counts the token sampled in this one, without seeding again.
    new_tokens[0, slot] = 7
    step()
    expected_counts[:, 7] += 1
    torch.testing.assert_close(counts.cpu(), expected_counts, rtol=0, atol=0)
    if ignored:
        expected_prefix = torch.zeros(vocab, dtype=torch.bool)
        expected_prefix[beam_tokens[0][:ignored]] = True
        prefix = handler.store.presence_prefix_cuda[slot].cpu()
        torch.testing.assert_close(prefix, expected_prefix, rtol=0, atol=0)


BEAM_PAD = -1
BEAM_VOCAB = 11
BEAM_SLOTS = 5
BEAM_WIDTH = 4


@dataclass(frozen=True)
class _BeamStep:
    """One decoding step of a scenario; every field carries one row per slot.

    Rows are in ascending slot order, matching the ``seq_slots`` handed to the op.
    """

    predecessor_beams: list[list[int]]
    """Parent beam of each beam, as the previous step's beam search would have written."""
    sampled_tokens: list[list[int]]
    """Token each beam sampled last step; ``BEAM_PAD`` where the parent had finished."""
    armed: list[bool]
    """Whether the slot sampled last step -- the ``has_previous_token`` latch."""
    num_beams: list[int]
    """Row-layout beam width; beams at or past it are re-parented but never folded.

    The sampler passes the static admission width here, so in production this only
    drops the beams of a narrower request sharing the engine; a beam left behind by a
    growing ``beam_width_array`` is dropped by its ``BEAM_PAD`` instead. The op's
    contract is the same either way, so the scenarios exercise both gates."""


@dataclass(frozen=True)
class _BeamCountScenario:
    name: str
    prompts: dict[int, list[int]]
    """Prompt tokens per slot, seeded onto every beam of that slot."""
    steps: list[_BeamStep]


_BEAM_COUNT_SCENARIOS = [
    # Every beam continues itself, so the histories just diverge.
    _BeamCountScenario(
        name="divergence",
        prompts={1: [2, 2, 5], 3: [7]},
        steps=[
            _BeamStep(
                predecessor_beams=[[0, 1, 2, 3], [0, 1, 2, 3]],
                sampled_tokens=[[1, 2, 3, 4], [5, 6, 7, 8]],
                armed=[True, True],
                num_beams=[4, 4],
            ),
            _BeamStep(
                predecessor_beams=[[0, 1, 2, 3], [0, 1, 2, 3]],
                sampled_tokens=[[2, 2, 2, 2], [7, 7, 7, 7]],
                armed=[True, True],
                num_beams=[4, 4],
            ),
        ],
    ),
    # Several beams share one parent and another parent is dropped entirely -- the
    # case a per-slot count row cannot represent.
    _BeamCountScenario(
        name="reconvergence",
        prompts={0: [3]},
        steps=[
            _BeamStep([[0, 0, 0, 0]], [[1, 2, 3, 4]], [True], [4]),
            _BeamStep([[2, 2, 0, 2]], [[5, 6, 7, 8]], [True], [4]),
            _BeamStep([[1, 1, 1, 1]], [[9, 9, 9, 9]], [True], [4]),
        ],
    ),
    # Beam width grows 1 -> BEAM_WIDTH: the context step is unarmed, then the first
    # generation step re-parents every beam onto beam 0 and folds its own token.
    _BeamCountScenario(
        name="vbws-growth",
        prompts={2: [4, 4]},
        steps=[
            _BeamStep([[0, 0, 0, 0]], [[6, BEAM_PAD, BEAM_PAD, BEAM_PAD]], [False], [1]),
            _BeamStep([[0, 0, 0, 0]], [[6, 7, 8, 9]], [True], [4]),
            _BeamStep([[0, 1, 2, 3]], [[1, 1, 1, 1]], [True], [4]),
        ],
    ),
    # Intermediate growth 2 -> 4: the previous step's map holds two valid entries and two
    # stale ones in the same slot, and the new beams inherit from beam 1, whose history
    # differs from beam 0's -- so a stale row that was not re-parented is detectable.
    _BeamCountScenario(
        name="vbws-growth-partial",
        prompts={0: [3]},
        steps=[
            _BeamStep([[0, 0, 0, 0]], [[1, 2, BEAM_PAD, BEAM_PAD]], [True], [2]),
            _BeamStep([[0, 1, 1, 1]], [[5, 6, 7, 8]], [True], [4]),
            _BeamStep([[0, 1, 2, 3]], [[9, 9, 9, 9]], [True], [4]),
        ],
    ),
    # A beam whose predecessor already finished emits BEAM_SEARCH_PAD_TOKEN.
    _BeamCountScenario(
        name="pad-token",
        prompts={4: [0]},
        steps=[
            _BeamStep([[0, 0, 0, 0]], [[1, 2, BEAM_PAD, BEAM_PAD]], [True], [4]),
            _BeamStep([[0, 1, 2, 3]], [[BEAM_PAD, 3, BEAM_PAD, 4]], [True], [4]),
        ],
    ),
    # A slot scheduled without sampling keeps a stale predecessor map; the
    # has_previous_token latch must make the whole step a no-op.
    _BeamCountScenario(
        name="unarmed-identity",
        prompts={1: [8, 8]},
        steps=[
            _BeamStep([[0, 0, 0, 0]], [[1, 2, 3, 4]], [True], [4]),
            _BeamStep([[3, 3, 3, 3]], [[5, 5, 5, 5]], [False], [4]),
            _BeamStep([[0, 1, 2, 3]], [[6, 6, 6, 6]], [True], [4]),
        ],
    ),
    # Beams at or past the request's layout width are re-parented but never folded --
    # a narrower request sharing a wider engine.
    _BeamCountScenario(
        name="narrow-request",
        prompts={0: [1]},
        steps=[
            _BeamStep([[0, 0, 0, 0]], [[2, 3, 4, 5]], [True], [4]),
            _BeamStep([[1, 3, 0, 0]], [[6, 7, 0, 0]], [True], [2]),
        ],
    ),
    # Multimodal placeholder ids land outside the vocab and must be dropped.
    _BeamCountScenario(
        name="out-of-range-token",
        prompts={3: [2]},
        steps=[_BeamStep([[0, 0, 0, 0]], [[BEAM_VOCAB, BEAM_VOCAB + 7, 1, -5]], [True], [4])],
    ),
]


def _beam_counts_reference(scenario: _BeamCountScenario) -> torch.Tensor:
    """Host replay of the per-beam occurrence counts.

    Mirrors the op's contract: on an armed slot every beam first takes over the
    history of ``predecessor_beams[beam]``, then the beams below the layout width
    append the token they sampled. Unarmed slots are left alone.
    """
    slots = sorted(scenario.prompts)
    history = {
        (slot, beam): list(prompt)
        for slot, prompt in scenario.prompts.items()
        for beam in range(BEAM_WIDTH)
    }
    for step in scenario.steps:
        advanced = dict(history)
        for index, slot in enumerate(slots):
            if not step.armed[index]:
                continue
            for beam in range(BEAM_WIDTH):
                inherited = list(history[(slot, step.predecessor_beams[index][beam])])
                token = step.sampled_tokens[index][beam]
                if beam < step.num_beams[index] and 0 <= token < BEAM_VOCAB:
                    inherited.append(token)
                advanced[(slot, beam)] = inherited
        history = advanced

    expected = torch.zeros((BEAM_SLOTS * BEAM_WIDTH, BEAM_VOCAB), dtype=torch.int32, device="cuda")
    for (slot, beam), tokens in history.items():
        for token in tokens:
            expected[slot * BEAM_WIDTH + beam, token] += 1
    return expected


@pytest.mark.parametrize(
    "scenario", _BEAM_COUNT_SCENARIOS, ids=[s.name for s in _BEAM_COUNT_SCENARIOS]
)
def test_beam_occurrence_counts_follow_each_beam_history(scenario: _BeamCountScenario) -> None:
    """``update_beam_occurrence_counts`` keeps one true history per beam.

    Each beam inherits its parent's counts and appends its own token, the torch
    counterpart of the C++ ``batchApplyPenalty`` workspace copy along ``parentIds``.
    """
    counts = torch.zeros((BEAM_SLOTS * BEAM_WIDTH, BEAM_VOCAB), dtype=torch.int32, device="cuda")
    active = torch.zeros(BEAM_SLOTS, dtype=torch.bool, device="cuda")
    has_previous_token = torch.zeros(BEAM_SLOTS, dtype=torch.bool, device="cuda")
    predecessor_beams = torch.zeros((BEAM_SLOTS, BEAM_WIDTH), dtype=torch.int32, device="cuda")
    new_tokens = torch.zeros(1, BEAM_SLOTS, BEAM_WIDTH, dtype=torch.int32, device="cuda")
    slots = sorted(scenario.prompts)
    seq_slots = torch.tensor(slots, dtype=torch.int64, device="cuda")

    # Seed every beam from the prompt, as PenaltyHandler._initialize_workspace does.
    for slot, prompt in scenario.prompts.items():
        active[slot] = True
        for beam in range(BEAM_WIDTH):
            for token in prompt:
                counts[slot * BEAM_WIDTH + beam, token] += 1

    for step in scenario.steps:
        for index, slot in enumerate(slots):
            predecessor_beams[slot] = torch.tensor(
                step.predecessor_beams[index], dtype=torch.int32, device="cuda"
            )
            new_tokens[0, slot] = torch.tensor(
                step.sampled_tokens[index], dtype=torch.int32, device="cuda"
            )
            has_previous_token[slot] = step.armed[index]
        Fusions.update_beam_occurrence_counts(
            counts,
            active,
            has_previous_token,
            torch.ones(BEAM_SLOTS, dtype=torch.bool, device="cuda"),
            new_tokens,
            predecessor_beams,
            seq_slots,
            torch.tensor(step.num_beams, dtype=torch.int32, device="cuda"),
            BEAM_WIDTH,
        )

    torch.testing.assert_close(counts, _beam_counts_reference(scenario), rtol=0, atol=0)


def test_single_beam_slot_sharing_a_beam_engine_is_routed_correctly() -> None:
    """A width-1 request on a beam engine must not be treated as a beam request.

    Beam width is per request, so once TRTLLM-14792 lifts the equal-width restriction a
    batch can mix the two. The single-beam slot must never be re-parented -- nothing
    writes its ``predecessor_beams`` row, so believing it would corrupt its history --
    while both kinds are penalized by the same packed pass, each against its own row.
    """
    max_beam_width, vocab, num_slots = 4, 32, 2
    beam_slot, plain_slot = 0, 1

    counts = torch.zeros((num_slots * max_beam_width, vocab), dtype=torch.int32, device="cuda")
    active = torch.ones(num_slots, dtype=torch.bool, device="cuda")
    armed = torch.ones(num_slots, dtype=torch.bool, device="cuda")
    is_beam = torch.tensor([True, False], dtype=torch.bool, device="cuda")
    seq_slots = torch.tensor([beam_slot, plain_slot], dtype=torch.int64, device="cuda")

    # Give the plain slot a hostile predecessor map: if it were believed, beam 0 would
    # inherit beam 3's counts.
    predecessor_beams = torch.zeros((num_slots, max_beam_width), dtype=torch.int32, device="cuda")
    predecessor_beams[plain_slot, :] = 3
    counts[plain_slot * max_beam_width + 3, 9] = 7  # poison beam 3 of the plain slot

    new_tokens = torch.zeros(1, num_slots, max_beam_width, dtype=torch.int32, device="cuda")
    new_tokens[0, beam_slot] = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="cuda")
    new_tokens[0, plain_slot] = torch.tensor([5, 6, 7, 8], dtype=torch.int32, device="cuda")

    Fusions.update_beam_occurrence_counts(
        counts,
        active,
        armed,
        is_beam,
        new_tokens,
        predecessor_beams,
        seq_slots,
        torch.tensor([max_beam_width, 1], dtype=torch.int32, device="cuda"),
        max_beam_width,
    )

    plain_base = plain_slot * max_beam_width
    assert int(counts[plain_base, 9].item()) == 0, "plain slot must not inherit beam 3"
    assert int(counts[plain_base, 5].item()) == 1, "plain slot folds only its own token"
    for token in (6, 7, 8):
        assert int(counts[plain_base, token].item()) == 0, "beams 1..3 must not fold"
    # The beam slot still behaves as before: every beam folds its own token.
    for beam, token in enumerate((1, 2, 3, 4)):
        assert int(counts[beam_slot * max_beam_width + beam, token].item()) == 1

    # The packed pass penalizes both kinds; the plain slot must read its beam-0 row and
    # not, say, beam 3's poisoned counts.
    rows = max_beam_width + 1  # beam slot: 4 rows; plain slot: 1
    logits = torch.linspace(-2.0, 2.0, steps=rows * vocab, device="cuda").view(rows, vocab)
    original = logits.clone()
    rep = torch.full((num_slots,), 2.0, device="cuda")
    zero = torch.zeros(num_slots, device="cuda")
    apply_batched_occurrence_penalties(
        logits,
        counts,
        None,
        active,
        armed,
        new_tokens,
        seq_slots,
        torch.tensor([0, max_beam_width], dtype=torch.int32, device="cuda"),
        torch.tensor([1, 1], dtype=torch.int32, device="cuda"),
        rep,
        zero,
        zero,
        torch.tensor([max_beam_width, 1], dtype=torch.int32, device="cuda"),
        max_beam_width,
        False,  # the fold already happened above
    )

    def penalized(x: torch.Tensor) -> torch.Tensor:
        return torch.where(x < 0, x * 2.0, x / 2.0)

    plain_row = max_beam_width
    # Token 5 is the plain slot's only counted token -> repetition branch.
    torch.testing.assert_close(
        logits[plain_row, 5], penalized(original[plain_row, 5]), rtol=1e-5, atol=1e-5
    )
    # Token 9 is only in the poisoned beam-3 row, which the plain slot must not read.
    torch.testing.assert_close(logits[plain_row, 9], original[plain_row, 9], rtol=0, atol=0)
    # Each beam row of the beam slot is penalized against its own token.
    for beam, token in enumerate((1, 2, 3, 4)):
        torch.testing.assert_close(
            logits[beam, token], penalized(original[beam, token]), rtol=1e-5, atol=1e-5
        )
        other = 1 + ((beam + 1) % 4)  # a token belonging to a different beam
        if other != token:
            torch.testing.assert_close(logits[beam, other], original[beam, other], rtol=0, atol=0)


def _seed_metadata(vocab_size: int, slot_capacity: int = 3) -> SimpleNamespace:
    return SimpleNamespace(
        enable_penalty=True,
        vocab_size=vocab_size,
        penalty_state=PenaltyState.create(slot_capacity=slot_capacity, vocab_size=vocab_size),
    )


def _seed_reference(
    prompt: list[int], ignore_length: int, vocab_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expected ``(counts row, unpacked prompt-mask row)`` after seeding one prompt."""
    ignore = max(0, min(ignore_length, len(prompt)))
    counts = torch.zeros(vocab_size, dtype=torch.int32)
    seen = torch.zeros(vocab_size, dtype=torch.bool)
    for position, token in enumerate(prompt):
        if not 0 <= token < vocab_size:
            continue
        if position < ignore:
            seen[token] = True
        else:
            counts[token] += 1
    return counts, seen


def _seed_prompt_tokens(vocab_size: int, dtype: torch.dtype = torch.int64) -> torch.Tensor:
    """Duplicates, both ends of a bitmask word (bits 0 and 31), and dropped ids."""
    ids = [0, 31, 31, 1, vocab_size - 1, 2, 2, 2, 31, 0, vocab_size - 1]
    ids += [-1, vocab_size, vocab_size + 40, 2**40]
    ids += [i % vocab_size for i in range(7, 7 + 3 * vocab_size, 3)]
    if dtype == torch.int32:
        ids = [i if i < 2**31 else -5 for i in ids]
    return torch.tensor(ids, dtype=dtype, pin_memory=True)


@pytest.mark.parametrize("vocab_size", [1, 33, 64, 997])
@pytest.mark.parametrize("ignore_length", [-1, 0, 1, 7, 11, 10_000])
@pytest.mark.parametrize("dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
def test_seed_prompt_matches_reference(
    vocab_size: int, ignore_length: int, dtype: torch.dtype
) -> None:
    meta = _seed_metadata(vocab_size)
    state = meta.penalty_state
    slot = 1
    prompt = _seed_prompt_tokens(vocab_size, dtype)
    # A second prompt with every in-vocab id moved up by one: its ignored ids share
    # words with the first prompt's but set different bits in them.
    shifted = [(i + 1) % vocab_size if 0 <= i < vocab_size else i for i in prompt.tolist()]
    other = torch.tensor(shifted, dtype=dtype, pin_memory=True)
    # Seed both into one slot: counts accumulate and mask bits OR into existing ones.
    seed_prompt(meta, slot, prompt, ignore_length)
    seed_prompt(meta, slot, other, ignore_length)
    # Invalid slots (padding row, negative) and an empty prompt are no-ops.
    seed_prompt(meta, state.dummy_row, prompt, ignore_length)
    seed_prompt(meta, -1, prompt, ignore_length)
    seed_prompt(meta, 0, torch.empty(0, dtype=dtype), ignore_length)

    counts, seen = _seed_reference(prompt.tolist(), ignore_length, vocab_size)
    other_counts, other_seen = _seed_reference(shifted, ignore_length, vocab_size)
    rows = torch.tensor([slot], device="cuda")
    torch.testing.assert_close(state.counts[slot].cpu(), counts + other_counts, rtol=0, atol=0)
    torch.testing.assert_close(
        _unpack_prompt_mask(state.prompt_mask, rows, vocab_size)[0].cpu(),
        seen | other_seen,
        rtol=0,
        atol=0,
    )
    # Padding bits past vocab_size stay clear, and every other row is untouched.
    unpacked = (
        (state.prompt_mask[slot].unsqueeze(-1) >> torch.arange(32, device="cuda")) & 1
    ).flatten()
    assert not unpacked[vocab_size:].any()
    others = [r for r in range(state.counts.size(0)) if r != slot]
    assert not state.counts[others].any()
    assert not state.prompt_mask[others].any()


@pytest.mark.parametrize("ignore_length", [0, 1, 4])
@pytest.mark.parametrize("dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
def test_seed_prompt_ignores_out_of_vocab_ids(ignore_length: int, dtype: torch.dtype) -> None:
    # Only dropped ids, so a clamped id that leaked into counts or the mask (at 0 or
    # vocab_size - 1) cannot hide behind a valid id that sets the same entry.
    vocab_size = 33
    meta = _seed_metadata(vocab_size)
    state = meta.penalty_state
    prompt = torch.tensor([-1, vocab_size, vocab_size + 40, -5], dtype=dtype, pin_memory=True)
    seed_prompt(meta, 1, prompt, ignore_length)
    assert not state.counts.any()
    assert not state.prompt_mask.any()


@pytest.mark.parametrize("ignore_length", [0, 64])
def test_seed_prompt_does_not_synchronize(ignore_length: int) -> None:
    vocab_size = 4096
    meta = _seed_metadata(vocab_size)
    prompt = _seed_prompt_tokens(vocab_size)
    seed_prompt(meta, 0, prompt, ignore_length)  # warm up allocations outside the check
    with assert_no_cuda_sync():
        seed_prompt(meta, 1, prompt, ignore_length)


def test_seed_prompt_reads_prompt_freed_while_copy_is_queued() -> None:
    vocab_size = 4096
    ignore_length = 100
    meta = _seed_metadata(vocab_size)
    state = meta.penalty_state
    prompt = _seed_prompt_tokens(vocab_size)
    expected_counts, expected_seen = _seed_reference(prompt.tolist(), ignore_length, vocab_size)
    # Load seed_prompt's kernels first (from device memory, leaving the pinned pool
    # alone): a cold first call can outlast the blocker below.
    seed_prompt(meta, 1, prompt.cuda(), ignore_length)
    torch.cuda.synchronize()
    # Hold the stream so the copy is still queued when the host releases the prompt
    # and refills a pinned buffer of the same size.
    torch.cuda._sleep(200_000_000)
    seed_prompt(meta, 0, prompt, ignore_length)
    copy_done = torch.cuda.Event()
    copy_done.record()
    num_tokens = prompt.numel()
    del prompt
    scribble = torch.empty(num_tokens, dtype=torch.int64, pin_memory=True)
    scribble.fill_(vocab_size - 1)
    assert not copy_done.query(), "the copy finished before the prompt was released"
    torch.cuda.synchronize()

    rows = torch.tensor([0], device="cuda")
    torch.testing.assert_close(state.counts[0].cpu(), expected_counts, rtol=0, atol=0)
    torch.testing.assert_close(
        _unpack_prompt_mask(state.prompt_mask, rows, vocab_size)[0].cpu(),
        expected_seen,
        rtol=0,
        atol=0,
    )


class _SlotRequest:
    """The request fields ``SpecMetadata._populate_penalty_params`` reads."""

    def __init__(
        self,
        tokens: list[int],
        prompt_len: int,
        *,
        context: bool,
        frequency: float,
        ignore: int = 0,
        slot: int = 2,
    ) -> None:
        self.py_seq_slot = slot
        self.orig_prompt_len = prompt_len
        self.sampling_config = SimpleNamespace(
            frequency_penalty=[frequency], prompt_ignore_length=[ignore]
        )
        self.is_context_init_state = context
        self.is_last_context_chunk = True
        self.tokens = tokens

    def get_tokens(self, beam: int) -> list[int]:
        return self.tokens


@pytest.mark.parametrize("ignore", [1, 2, 10_000])
def test_spec_slot_is_reset_and_seeded_for_a_generation_only_request(ignore: int) -> None:
    """A disaggregated generation request reaches its slot without a context step.

    ``ignore`` is the prompt_ignore_length of the requests that hold generated tokens: at,
    one past and far past their one-token prompt.
    """
    vocab_size = 16
    meta = _seed_metadata(vocab_size)
    meta._penalty_value = SpecMetadata._penalty_value
    meta._request_tokens = SpecMetadata._request_tokens
    state = meta.penalty_state
    # Slot 2 of three, next to a request that holds slot 0 throughout.

    def populate(request: _SlotRequest | LlmRequest) -> tuple[torch.Tensor, torch.Tensor]:
        SpecMetadata._populate_penalty_params(meta, [request])
        slot = request.py_seq_slot
        seen = _unpack_prompt_mask(
            state.prompt_mask, torch.tensor([slot], device="cuda"), vocab_size
        )
        return state.counts[slot].cpu(), seen[0].cpu()

    neighbour = _SlotRequest([10, 10], 2, context=True, frequency=0.5, slot=0)
    SpecMetadata._populate_penalty_params(meta, [neighbour])
    neighbour_counts = state.counts[0].cpu()
    assert neighbour_counts[10] == 2

    # A slot that never had an occupant.
    fresh = _SlotRequest([8], 1, context=False, frequency=0.5)
    torch.testing.assert_close(populate(fresh)[0], _seed_reference([8], 0, vocab_size)[0])

    # A context request prefilling in chunks takes the slot only at its last chunk.
    previous = _SlotRequest([1, 2], 2, context=True, frequency=0.5, ignore=1)
    previous.is_last_context_chunk = False
    state.counts[2, 11] += 1
    held = state.counts[2].cpu()
    torch.testing.assert_close(populate(previous)[0], held, rtol=0, atol=0)
    previous.is_last_context_chunk = True
    counts, seen = populate(previous)
    torch.testing.assert_close(counts, _seed_reference([1, 2], 1, vocab_size)[0])
    torch.testing.assert_close(seen, _seed_reference([1, 2], 1, vocab_size)[1])
    # Its first generation step keeps the token the context step counted.
    state.counts[2, 13] += 1
    counts[13] += 1
    previous.is_context_init_state = False
    torch.testing.assert_close(populate(previous)[0], counts, rtol=0, atol=0)
    state.counts[2, 9] += 1  # a token the previous occupant generated

    # Prompt [3] plus the token 4 the context worker generated: the ignored prefix stops at
    # the prompt, so 4 is counted like the tokens generated here.
    request = _SlotRequest([3, 4], 1, context=False, frequency=0.5, ignore=ignore)
    expected_counts, expected_seen = _seed_reference([3, 4], 1, vocab_size)
    counts, seen = populate(request)
    torch.testing.assert_close(counts, expected_counts, rtol=0, atol=0)
    torch.testing.assert_close(seen, expected_seen, rtol=0, atol=0)
    # Seeded once: a later step keeps what the request accumulated since.
    state.counts[2, 7] += 1
    expected_counts[7] += 1
    counts, seen = populate(request)
    torch.testing.assert_close(counts, expected_counts, rtol=0, atol=0)
    torch.testing.assert_close(seen, expected_seen, rtol=0, atol=0)

    unpenalized = _SlotRequest([5, 6], 1, context=False, frequency=0.0)
    counts, seen = populate(unpenalized)
    assert not counts.any() and not seen.any()

    # A slot whose owner is gone is taken by the next request.
    del unpenalized, request
    assert state.slot_owner[2]() is None
    successor = _SlotRequest([12], 1, context=False, frequency=0.5)
    torch.testing.assert_close(populate(successor)[0], _seed_reference([12], 0, vocab_size)[0])

    # A paused request replays its context, on its slot or another, with the tokens it
    # generated as its prompt: they are seeded too, and the ignored prefix stays within the
    # prompt as submitted. Native pause keeps py_orig_prompt_len; recompute grows it.
    for recompute, slot in itertools.product((False, True), (2, 1)):
        paused = LlmRequest(
            request_id=7,
            max_new_tokens=8,
            input_tokens=[3],
            sampling_config=SamplingConfig(
                SamplingParams(
                    frequency_penalty=0.5, prompt_ignore_length=ignore
                )._get_sampling_config()
            ),
            is_streaming=False,
        )
        paused.py_seq_slot = 2
        paused.context_chunk_size = paused.prompt_len
        counts, _ = populate(paused)
        torch.testing.assert_close(counts, _seed_reference([3], 1, vocab_size)[0])
        paused.state = LlmRequestState.GENERATION_IN_PROGRESS
        for token in (4, 5):
            paused.add_new_token(token, 0)
            state.counts[2, token] += 1  # as the step that sampled it does
        if recompute:
            paused.reset_for_recompute(1024)
        else:
            paused.pause(1024)
        paused.py_seq_slot = slot
        paused.context_chunk_size = paused.prompt_len
        assert paused.is_context_init_state and paused.is_last_context_chunk
        assert (paused.orig_prompt_len, paused.py_orig_prompt_len) == (1, 3 if recompute else 1)
        counts, seen = populate(paused)
        expected_counts, expected_seen = _seed_reference([3, 4, 5], 1, vocab_size)
        torch.testing.assert_close(counts, expected_counts, rtol=0, atol=0)
        torch.testing.assert_close(seen, expected_seen, rtol=0, atol=0)

    # The neighbour's slot kept its occupant and its history through every change of slot 2.
    assert state.slot_owner[0]() is neighbour
    torch.testing.assert_close(state.counts[0].cpu(), neighbour_counts, rtol=0, atol=0)


@pytest.mark.parametrize("prompt_ignore_length", [0, 3, 13, 14, 100])
@pytest.mark.parametrize("cp_size", [4, 8], ids=["cp4", "cp8_with_an_empty_rank"])
# With a remote tail the context server sends no first token.
@pytest.mark.parametrize("generated", [[7, 3], []], ids=["first_tokens", "remote_tail"])
def test_disaggregated_helix_ranks_seed_the_whole_prompt(
    prompt_ignore_length: int, cp_size: int, generated: list[int]
) -> None:
    """Each CP rank of a disaggregated Helix generation server holds its own slice of the
    prompt. Both samplers seed the whole prompt merge_helix_requests keeps, so every rank,
    and each child sequence, starts from the history of the same request without Helix."""
    vocab_size, slot = 16, 1
    # 7 blocks of 2 tokens: the slices differ in length and content, and over 8 ranks
    # the last one holds none of the prompt.
    prompt = [3, 3, 4, 5, 9, 9, 9, 1, 2, 3, 15, 0, 6]
    # A remote-tail request reaches the generation server without a first token and
    # replays the tail of its prompt in context chunks there.
    remote_tail = not generated
    remote_tail_args = (
        {
            "type": tllme.RequestType.REQUEST_TYPE_GENERATION_ONLY,
            "context_phase_params": tllme.ContextPhaseParams([], 1, None, None, None, None),
        }
        if remote_tail
        else {}
    )
    item = RequestQueueItem(
        id=1,
        request=tllme.Request(
            input_token_ids=prompt,
            max_tokens=8,
            sampling_config=SamplingParams(
                temperature=1.0,
                top_k=8,
                n=2,
                frequency_penalty=0.5,
                prompt_ignore_length=prompt_ignore_length,
            )._get_sampling_config(),
            **remote_tail_args,
        ),
        child_req_ids=[2],
    )

    def seeded(request: LlmRequest) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Counts row of each sampler and the one-model prompt mask, after admission."""
        for token in generated:
            request.add_new_token(token, 0)
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        request.py_seq_slot = slot

        handler = PenaltyHandler(max_num_sequences=2, max_beam_width=1, device="cuda")
        _admit(handler, request, slot)
        handler.apply(
            torch.zeros(1, vocab_size, device="cuda"),
            [request],
            new_tokens=torch.zeros(1, 2, 1, dtype=torch.int32, device="cuda"),
            seq_slots=torch.tensor([slot], dtype=torch.int64, device="cuda"),
            request_offsets=torch.zeros(1, dtype=torch.int32),
            request_num_steps=torch.tensor([1], dtype=torch.int32),
        )
        torch_sampler_counts = handler.store.counts_cuda[slot].cpu()

        meta = _seed_metadata(vocab_size)
        meta._penalty_value = SpecMetadata._penalty_value
        meta._request_tokens = SpecMetadata._request_tokens
        SpecMetadata._populate_penalty_params(meta, [request])
        seen = _unpack_prompt_mask(
            meta.penalty_state.prompt_mask, torch.tensor([slot], device="cuda"), vocab_size
        )
        return torch_sampler_counts, meta.penalty_state.counts[slot].cpu(), seen[0].cpu()

    def replayed(request: LlmRequest) -> tuple[torch.Tensor, torch.Tensor]:
        """One-model counts row and prompt mask of a request that replays its prompt in
        context chunks: an earlier chunk leaves the slot alone, the last one seeds it."""
        request.state = LlmRequestState.CONTEXT_INIT
        request.py_seq_slot = slot
        meta = _seed_metadata(vocab_size)
        meta._penalty_value = SpecMetadata._penalty_value
        meta._request_tokens = SpecMetadata._request_tokens
        state = meta.penalty_state
        if request.prompt_len > 1:
            state.counts[slot] = 1  # the previous occupant's
            request.context_current_position = 0
            request.context_chunk_size = 1
            assert request.is_context_init_state and not request.is_last_context_chunk
            SpecMetadata._populate_penalty_params(meta, [request])
            assert state.slot_owner[slot] is None
            assert bool((state.counts[slot] == 1).all())
            request.move_to_next_context_chunk()
        request.context_chunk_size = request.prompt_len - request.context_current_position
        assert request.is_context_init_state and request.is_last_context_chunk
        SpecMetadata._populate_penalty_params(meta, [request])
        assert state.slot_owner[slot]() is request
        seen = _unpack_prompt_mask(
            state.prompt_mask, torch.tensor([slot], device="cuda"), vocab_size
        )
        return state.counts[slot].cpu(), seen[0].cpu()

    (unsliced, _) = merge_requests_to_llm_requests([item], exclude_last_generation_logits=False)
    expected = seeded(unsliced)
    reference_counts, reference_seen = _seed_reference(
        prompt + generated, min(prompt_ignore_length, len(prompt)), vocab_size
    )
    for state in expected[:2]:
        torch.testing.assert_close(state, reference_counts, rtol=0, atol=0)
    torch.testing.assert_close(expected[2], reference_seen, rtol=0, atol=0)

    slices = set()
    for cp_rank in range(cp_size):
        requests = merge_helix_requests(
            [item],
            cp_rank=cp_rank,
            cp_size=cp_size,
            tokens_per_block=2,
            exclude_last_generation_logits=False,
        )
        parent, child = requests
        assert child.py_helix_prompt is parent.py_helix_prompt
        slices.add(tuple(parent.get_tokens(0)))
        for request in requests:
            for actual, wanted in zip(seeded(request), expected):
                torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    assert len(slices) == cp_size
    if not remote_tail:
        return
    (unsliced, _) = merge_requests_to_llm_requests([item], exclude_last_generation_logits=False)
    ranks = [
        merge_helix_requests(
            [item],
            cp_rank=cp_rank,
            cp_size=cp_size,
            tokens_per_block=2,
            exclude_last_generation_logits=False,
        )[0]
        for cp_rank in range(cp_size)
    ]
    for request in (unsliced, *ranks):
        assert request.is_generation_only_request
        counts, seen = replayed(request)
        torch.testing.assert_close(counts, reference_counts, rtol=0, atol=0)
        torch.testing.assert_close(seen, reference_seen, rtol=0, atol=0)
