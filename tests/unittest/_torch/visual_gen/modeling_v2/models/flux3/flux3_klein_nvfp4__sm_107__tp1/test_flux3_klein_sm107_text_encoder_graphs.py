# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the sm_107 target's CUDA-graphed text encoder (``text_encoder.TextEncoderGraphs``,
built by the pipeline under the ``text_rms_norm`` lever, on by default) on the klein checkpoint's
Qwen3-VL text encoder. Its context against V1's encoder is checked by
``test_flux3_klein_sm107_v1_parity.py``.

* ``capture`` keeps the graph of each warmup text window (it checks the replay itself).
* A replay is bitwise ``encode_prompt`` (the eager encoder) on other prompts of the window,
  with the same shape, dtype and contiguous layout, with and without ``copy_removals``.
* A prompt of another window and a window-filling prompt (no padding) run the eager encoder.

SM107 only (skipped on other GPUs).
"""

import os

import pytest
import torch
from utils.llm_data import get_checkpoint

from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1 import (  # noqa: E501
    text_encoder,
)
from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import WARMUP_TEXT_WINDOWS
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="The FLUX.3-klein NVFP4 sm_107 Modeling V2 target runs on sm_107",
)

KLEIN = "flux-3-image-klein"
PROMPTS = (
    "a red fox in fresh snow, morning light",
    "an isometric city block at night with neon signs",
    "macro photo of a dew drop on a leaf",
)


@pytest.fixture(scope="module")
def encoder():
    directory = os.path.join(get_checkpoint(KLEIN), PipelineComponent.TEXT_ENCODER.value)
    model, processor = text_encoder.load(
        directory, torch.bfloat16, torch.device("cuda"), frozenset({"text_rms_norm"})
    )
    yield model, processor
    del model
    torch.cuda.empty_cache()


def _window_prompt(processor, window: int) -> str:
    """The shortest prompt of repeated words whose text window is ``window`` (the pipeline's
    warmup prompt)."""
    words = ["warmup"]
    while text_encoder.tokenize(processor, " ".join(words))[0].shape[1] < window:
        words.append("warmup")
    return " ".join(words)


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor, what: str) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, what
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    ), what


class _Calls:
    def __init__(self, fn):
        self.fn = fn
        self.count = 0

    def __call__(self, *args, **kwargs):
        self.count += 1
        return self.fn(*args, **kwargs)


@pytest.mark.parametrize("cat", [False, True], ids=["stack", "copy_removals"])
def test_replay_is_bitwise_the_eager_encoder(encoder, cat, monkeypatch) -> None:
    model, processor = encoder
    graphs = text_encoder.TextEncoderGraphs(model, cat=cat)
    window = WARMUP_TEXT_WINDOWS[0]
    prompt = _window_prompt(processor, window)
    ids, mask = text_encoder.tokenize(processor, prompt)
    check = text_encoder.tokenize(processor, f"{prompt} check")
    captured, note = graphs.capture(ids, mask, checks=[check])
    assert captured, note

    eager = _Calls(text_encoder.encode_prompt)
    monkeypatch.setattr(text_encoder, "encode_prompt", eager)
    replayed = 0
    for text in PROMPTS:
        ids, mask = text_encoder.tokenize(processor, text)
        if ids.shape[1] != window:
            continue
        expected = eager.fn(model, ids, mask, cat=cat)
        calls = eager.count
        actual = graphs.encode(ids, mask)
        assert eager.count == calls, f"{text!r} ran the eager encoder"
        # A copy of the graph's output, laid out as a fresh contiguous tensor.
        assert actual.is_contiguous(), text
        _assert_bitwise(actual, expected, text)
        replayed += 1
    assert replayed, f"no test prompt has the T={window} window"


def test_other_windows_and_full_prompts_run_the_eager_encoder(encoder, monkeypatch) -> None:
    model, processor = encoder
    graphs = text_encoder.TextEncoderGraphs(model)
    window = WARMUP_TEXT_WINDOWS[0]
    prompt = _window_prompt(processor, window)
    check = text_encoder.tokenize(processor, f"{prompt} check")
    captured, note = graphs.capture(*text_encoder.tokenize(processor, prompt), checks=[check])
    assert captured, note

    eager = _Calls(text_encoder.encode_prompt)
    monkeypatch.setattr(text_encoder, "encode_prompt", eager)
    # Another window: no graph.
    other = text_encoder.tokenize(processor, _window_prompt(processor, WARMUP_TEXT_WINDOWS[1]))
    assert other[0].shape[1] != window
    _assert_bitwise(graphs.encode(*other), eager.fn(model, *other), "another window")
    assert eager.count == 1
    # The window's ids with no padding: eager Transformers drops the mask, so no replay.
    ids, mask = text_encoder.tokenize(processor, prompt)
    full = torch.ones_like(mask)
    _assert_bitwise(graphs.encode(ids, full), eager.fn(model, ids, full), "full window")
    assert eager.count == 2
