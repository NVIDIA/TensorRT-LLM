# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of chunked prefill on a small Inkling 2 model (`_inkling2_small_model.py`).

Each chunk reads the convolution windows and the KV pages the previous chunks left, while the KV
cache recycles the sliding-window pages behind the window. Where chunks fall must not change any
token's logits, nor those of the decode steps after the prompt.

Steps of different sizes round differently, which the random model amplifies, so a chunked
prefill gives the whole prompt's logits only nearly. The test compares the logits of the tokens
after the first chunk and of the decode steps by two statistics that a few such tokens barely
move (`logit_statistics`), and those of the decode steps alone, since only they read the state
the last chunk leaves. A prefill that loses its convolution windows or its KV pages between
chunks, or after the last one, is the negative control.
"""

import _inkling2_small_model as small
import pytest
import torch

pytestmark = small.REQUIRES_SM103

#: Nine 32-token blocks and one token: well past the 64-token window and the tau floor (32).
PROMPT_LEN = 289
#: Enough decode steps for the statistics of the decode steps alone to be steady.
DECODE_STEPS = 64
#: Chunks smaller and larger than the window, and one-token first and last chunks.
CHUNKINGS = {
    "1+288": [1, 288],
    "32x9+1": [32] * 9 + [1],
    "64x4+33": [64] * 4 + [33],
    "128+128+33": [128, 128, 33],
    "200+89": [200, 89],
    "288+1": [288, 1],
}
VOCAB = small.VOCAB

model = small.model_fixture()


@pytest.fixture(scope="module")
def inputs():
    g = torch.Generator().manual_seed(1)
    prompt = torch.randint(0, VOCAB, (PROMPT_LEN,), generator=g).tolist()
    tokens = torch.randint(0, VOCAB, (DECODE_STEPS,), generator=g).tolist()
    return prompt, tokens


def _run(model, inputs, chunks, between_chunks=None, after_prefill=None):
    """The prompt's logits `[P, vocab]` and the decode steps' `[steps, vocab]`."""
    prompt, tokens = inputs
    request = model.new_request(prompt, max_new_tokens=DECODE_STEPS + 1)
    try:
        prefill = model.prefill(request, chunks, between_chunks)
        if after_prefill is not None:
            after_prefill(request)
        decode = torch.cat([model.decode([request], [t]) for t in tokens])
    finally:
        model.release(request)
    return prefill[:, :VOCAB], decode[:, :VOCAB]


def _after_first_chunk(run, first_chunk):
    """The logits of the prompt's tokens after the first chunk, then of the decode steps."""
    prefill, decode = run
    return torch.cat([prefill[first_chunk:], decode])


@pytest.fixture(scope="module")
def whole(model, inputs):
    return _run(model, inputs, [PROMPT_LEN])


@pytest.fixture(scope="module")
def chunked(model, inputs):
    return {name: _run(model, inputs, chunks) for name, chunks in CHUNKINGS.items()}


def test_the_reference_gives_finite_logits_that_depend_on_the_tokens(whole):
    prefill, decode = whole
    assert prefill.shape == (PROMPT_LEN, VOCAB) and decode.shape == (DECODE_STEPS, VOCAB)
    assert torch.isfinite(prefill).all() and torch.isfinite(decode).all()
    # A model whose logits ignored the tokens would pass every comparison below.
    assert prefill.std(dim=0).mean() > 0.1


@pytest.mark.parametrize("name", list(CHUNKINGS))
def test_where_chunks_fall_does_not_change_the_logits(chunked, whole, name):
    first = CHUNKINGS[name][0]
    small.assert_logits_agree(
        _after_first_chunk(chunked[name], first), _after_first_chunk(whole, first)
    )
    small.assert_logits_agree(chunked[name][1], whole[1])


def _lose_windows(model, request):
    slot = model.conv_slot(request)
    for layer in range(model.dims.num_layers):
        for window in model.manager.conv_state(layer).values():
            window[slot].zero_()


def _lose_pages(model, request):
    for layer in range(model.dims.num_layers):
        (pages,) = model.manager.get_batch_cache_indices([request.py_request_id], layer_idx=layer)
        buffers = model.manager.get_buffers(layer)
        buffers[torch.tensor([p for p in pages if p >= 0], device=buffers.device)] = 0


@pytest.mark.parametrize(
    ("lose", "name"),
    [(_lose_windows, "32x9+1"), (_lose_pages, "200+89")],
    ids=["windows", "pages"],
)
def test_the_comparison_sees_a_prefill_that_loses_its_state(
    model, inputs, whole, chunked, name, lose
):
    """Negative control: zeroing the request's convolution windows after each of many short chunks,
    or its KV pages after a chunk longer than the window, leaves the first chunk's logits as they
    were and breaks both bounds."""
    first = CHUNKINGS[name][0]
    lossy = _run(model, inputs, CHUNKINGS[name], lambda request: lose(model, request))
    assert torch.equal(lossy[0][:first], chunked[name][0][:first])
    mean, agreement = small.logit_statistics(
        _after_first_chunk(lossy, first), _after_first_chunk(whole, first)
    )
    assert mean > small.MAX_MEAN_DIFFERENCE, f"mean logit difference {mean:.3f}"
    assert agreement < small.MIN_AGREEMENT, f"most likely tokens agree for {agreement:.1%}"


@pytest.mark.parametrize("lose", [_lose_windows, _lose_pages], ids=["windows", "pages"])
def test_the_comparison_sees_decode_steps_that_lose_the_last_chunks_state(
    model, inputs, whole, chunked, lose
):
    """Negative control: zeroing the request's convolution windows, or its KV pages, after the
    last chunk leaves the prompt's logits as they were and breaks both bounds on the decode
    steps."""
    name = "128+128+33"
    lossy = _run(model, inputs, CHUNKINGS[name], after_prefill=lambda request: lose(model, request))
    assert torch.equal(lossy[0], chunked[name][0])
    mean, agreement = small.logit_statistics(lossy[1], whole[1])
    assert mean > small.MAX_MEAN_DIFFERENCE, f"mean logit difference {mean:.3f}"
    assert agreement < small.MIN_AGREEMENT, f"most likely tokens agree for {agreement:.1%}"
