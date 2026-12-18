# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of KV cache block reuse on a small Inkling 2 model (`_inkling2_small_model.py`).

The KV cache manager saves a request's prompt for reuse at its end, the convolution windows with
the KV pages: they are the recurrent state of its twin layers, saved at the snapshot point. A later
request whose prompt extends that one reuses the prefix: it starts from the saved windows and
computes the rest, and its logits are those of computing the same chunks without reuse. Each test
saves a prefix of its own, so that no test reuses another's.

Two images of one size put the same token ids in a prompt, so the manager keys an image's
placeholders by the image's content hash: a request reuses a prefix with an image only when its
image is the saved one, and then goes on from the rows of the images after it.
"""

import _inkling2_small_model as small
import pytest
import torch

from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103,
    reason="the target's kernels are certified on sm_103 only",
)

#: Six 32-token blocks, past the 64-token window; the suffix follows the prefix.
PREFIX = 192
SUFFIX = 40
DECODE_STEPS = 3
VOCAB = small.SMALL_TEXT["unpadded_vocab_size"]
#: The reused request takes the steps of the reference, so the logits agree to rounding.
ATOL = 1e-2

#: Each test's prompt, by seed.
_RESTORE, _LOGITS, _CONTROL, _IMAGE_KEY, _IMAGE_LOGITS = 11, 12, 13, 14, 15
#: An image of 2 x 3 tiles. A prompt with images holds one after `BEFORE_IMAGE` tokens of its
#: prefix and one after `BEFORE_IMAGE` tokens of its suffix.
IMAGE_SIZE = (80, 120)
IMAGE_TILES = 6
BEFORE_IMAGE = 10
#: Content hashes as the input processor gives them, 8 int32 each: of the prefix's image, of
#: another image of its size, and of the suffix's image.
HASH_SAVED, HASH_OTHER, HASH_SUFFIX = [1] * 8, [2] * 8, [3] * 8


def _inputs(seed: int):
    """A prompt of `PREFIX + SUFFIX` tokens and the tokens of the decode steps after it."""
    g = torch.Generator().manual_seed(seed)
    prompt = torch.randint(0, VOCAB, (PREFIX + SUFFIX,), generator=g).tolist()
    tokens = torch.randint(0, VOCAB, (DECODE_STEPS,), generator=g).tolist()
    return prompt, tokens


def _image_inputs(seed: int):
    """A prompt of `PREFIX + SUFFIX` tokens with an image in its prefix and one in its suffix, the
    payload of the first image and of both, and the tokens of the decode steps after the prompt."""
    g = torch.Generator().manual_seed(seed)
    text = torch.randint(0, small.IMAGE_ID, (PREFIX + SUFFIX,), generator=g).tolist()
    prompt = list(text)
    for start in (BEFORE_IMAGE, PREFIX + BEFORE_IMAGE):
        prompt[start : start + IMAGE_TILES] = [small.IMAGE_ID] * IMAGE_TILES
    tokens = torch.randint(0, small.IMAGE_ID, (DECODE_STEPS,), generator=g).tolist()
    # One generator seed gives the first image of both payloads the same pixels.
    first = small.random_images([IMAGE_SIZE], seed)
    both = small.random_images([IMAGE_SIZE, IMAGE_SIZE], seed)
    return prompt, first, both, tokens


def _suffix_and_decode(model, request, chunks, tokens, images=None):
    """The suffix's logits and the decode steps' after it, `[SUFFIX + steps, vocab]`."""
    try:
        prefill = model.prefill(request, chunks, images=images)
        decode = torch.cat([model.decode([request], [t]) for t in tokens])
    finally:
        model.release(request)
    return torch.cat([prefill[-SUFFIX:], decode])[:, :VOCAB]


@pytest.fixture(scope="module")
def references():
    """Each prompt computed in the same two chunks, without reuse, by seed."""
    with small.SmallModel(seed=0) as model:
        out = {}
        for seed in (_LOGITS, _CONTROL):
            prompt, tokens = _inputs(seed)
            out[seed] = _suffix_and_decode(
                model, model.new_request(prompt), [PREFIX, SUFFIX], tokens
            )
        prompt, _, both, tokens = _image_inputs(_IMAGE_LOGITS)
        out[_IMAGE_LOGITS] = _suffix_and_decode(
            model, model.new_request(prompt), [PREFIX, SUFFIX], tokens, images=both
        )
        return out


@pytest.fixture(scope="module")
def model():
    with small.SmallModel(seed=0, block_reuse=True) as m:
        yield m


def _save_prefix(model, prompt, images=None, image_hashes=None):
    """Compute the prompt's prefix as a request of its own, which the manager saves for reuse;
    that request's windows `[layer][stream]` after it."""
    request = model.new_request(prompt[:PREFIX], image_hashes=image_hashes)
    try:
        model.prefill(request, [PREFIX], images=images)
        slot = model.conv_slot(request)
        return [
            {name: window[slot].clone() for name, window in model.manager.conv_state(layer).items()}
            for layer in range(model.dims.num_layers)
        ]
    finally:
        model.release(request)


def test_a_request_reuses_the_saved_prefix_with_its_windows(model):
    prompt, _ = _inputs(_RESTORE)
    saved = _save_prefix(model, prompt)
    manager = model.manager
    request = model.new_request(prompt)
    manager.prepare_expect_snapshot_points([request])
    request.context_chunk_size = len(prompt)
    try:
        assert manager.prepare_context(request)
        assert request.context_current_position == PREFIX
        assert manager.resize_context(request, SUFFIX)
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [request]
        manager.prepare_resources(batch)
        slot = model.conv_slot(request)
        for layer in range(model.dims.num_layers):
            for name, window in manager.conv_state(layer).items():
                assert torch.equal(window[slot], saved[layer][name]), (layer, name)
    finally:
        model.release(request)


def test_a_reused_prefix_gives_the_logits_of_computing_it(model, references):
    prompt, tokens = _inputs(_LOGITS)
    _save_prefix(model, prompt)
    # `prefill` checks that the request starts after the reused prefix.
    reused = _suffix_and_decode(model, model.new_request(prompt), [SUFFIX], tokens)
    torch.testing.assert_close(reused, references[_LOGITS], atol=ATOL, rtol=0)


def test_the_comparison_sees_lost_windows(model, references):
    """Negative control: the reused request with its windows zeroed before the suffix."""
    prompt, _ = _inputs(_CONTROL)
    _save_prefix(model, prompt)
    real_forward = model._forward

    def forward_without_windows(requests, *args, **kwargs):
        slot = model.conv_slot(requests[0])
        for layer in range(model.dims.num_layers):
            for window in model.manager.conv_state(layer).values():
                window[slot].zero_()
        return real_forward(requests, *args, **kwargs)

    request = model.new_request(prompt)
    model._forward = forward_without_windows
    try:
        prefill = model.prefill(request, [SUFFIX])
    finally:
        model._forward = real_forward
        model.release(request)
    lossy = prefill[-SUFFIX:, :VOCAB]
    assert (lossy - references[_CONTROL][:SUFFIX]).abs().mean() > 50 * ATOL


def test_a_request_reuses_a_prefix_only_with_the_saved_image(model):
    prompt, first, both, _ = _image_inputs(_IMAGE_KEY)
    _save_prefix(model, prompt, images=first, image_hashes=[HASH_SAVED])
    # `prefill` checks where the request starts. With another image under the same token ids it
    # starts at the first token. With the saved image it starts after the prefix.
    for image_hash, computed in ((HASH_OTHER, PREFIX + SUFFIX), (HASH_SAVED, SUFFIX)):
        request = model.new_request(prompt, image_hashes=[image_hash, HASH_SUFFIX])
        try:
            model.prefill(request, [computed], images=both)
        finally:
            model.release(request)


def test_a_reused_prefix_with_an_image_gives_the_logits_of_computing_it(model, references):
    prompt, first, both, tokens = _image_inputs(_IMAGE_LOGITS)
    _save_prefix(model, prompt, images=first, image_hashes=[HASH_SAVED])
    # The suffix's step computes the second image's rows only: the first image's are reused.
    request = model.new_request(prompt, image_hashes=[HASH_SAVED, HASH_SUFFIX])
    reused = _suffix_and_decode(model, request, [SUFFIX], tokens, images=both)
    torch.testing.assert_close(reused, references[_IMAGE_LOGITS], atol=ATOL, rtol=0)
