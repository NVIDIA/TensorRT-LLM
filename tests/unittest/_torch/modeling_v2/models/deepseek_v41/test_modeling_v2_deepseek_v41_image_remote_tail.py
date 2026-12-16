# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An image prompt with `bounded_replay_on_generation` on the DeepSeek-V4.1 targets, as stock declines it.

`PyExecutor._configure_csa2_remote_tail` rejects image requests on both the context and generation
servers. It reads the replay switches through `model_engine.model.model`. The text and image classes
expose the same switches, so the same check applies to both. Text requests retain their replay contract.
"""

import importlib
from types import SimpleNamespace as NS
from typing import Any

import pytest
from torch import nn

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestType
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

pytestmark = pytest.mark.cpu_only

_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41"
_IMAGE_CLASSES = {
    "dep2": (
        "flash_nvfp4__sm_103__dep2",
        "DeepseekV41FlashNvfp4Sm103Dep2ForConditionalGenerationV2",
    ),
    "dep": ("flash_nvfp4__sm_103__dep", "DeepseekV41FlashNvfp4Sm103DepForConditionalGenerationV2"),
    "tep8": (
        "flash_nvfp4__sm_103__tep8_moe_tp4_ep2",
        "DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2ForConditionalGenerationV2",
    ),
}
_WINDOW, _PROMPT = 140, 1000


def _core(context_only: bool) -> nn.Module:
    """The text target's core as the executor reads it (the switches `csa2_remote_tail_policy` sets)."""
    core = nn.Module()
    core.disagg_remote_tail_replay, core.disagg_context_only = True, context_only
    core.decoder_replay_split, core.decoder_replay_window = 20, _WINDOW
    return core


def _image_model(name: str, core: nn.Module) -> nn.Module:
    """The target's image class around a text target whose core is `core` (no weights: only the forwards)."""
    mod, cls = _IMAGE_CLASSES[name]
    images = object.__new__(getattr(importlib.import_module(f"{_PKG}.{mod}.modeling"), cls))
    nn.Module.__init__(images)
    llm = nn.Module()
    llm.model = core
    images.llm = llm
    return images


@pytest.mark.parametrize("name", list(_IMAGE_CLASSES))
def test_the_engine_reads_the_text_target_through_the_image_class(name: str) -> None:
    """The image class exposes the core, step hooks, draft loader and sampling mode.

    Missing hooks stay absent. Module traversal finds each weight setup hook only on the text target.
    """
    images = _image_model(name, _core(context_only=False))
    llm: Any = images.llm
    llm.samples_from_vocab_shards = True
    for hook in ("prepare_request_inputs", "prepare_adp_inputs", "release_request_state"):
        setattr(llm, hook, lambda *args, hook=hook, **kwargs: hook)
        assert getattr(images, hook)() == hook
    assert images.model is llm.model and images.samples_from_vocab_shards is True
    # A text target without a draft checkpoint: the name stays absent.
    assert getattr(images, "load_draft_weights", None) is None
    llm.load_draft_weights = lambda weights: weights
    assert images.load_draft_weights("draft") == "draft"
    llm.post_load_weights = llm.setup_aliases = llm.cache_derived_state = lambda: None
    for hook in ("post_load_weights", "setup_aliases", "cache_derived_state"):
        assert not hasattr(images, hook)


def _executor(model) -> NS:
    return NS(
        model_engine=NS(model=model),
        kv_cache_transceiver=NS(pipeline_transfer_enabled=False),
        scheduler=NS(max_context_length=None),
        max_num_tokens=8192,
        is_warmup=False,
    )


def _request(source: bool, image: bool) -> NS:
    params = NS(remote_tail_start=None if source else _PROMPT - _WINDOW, schedule_style=None)
    kind = (
        LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
        if source
        else LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
    )
    return NS(
        py_disaggregated_params=params,
        py_llm_request_type=kind,
        prompt_len=_PROMPT,
        py_beam_width=1,
        py_return_context_logits=False,
        py_multimodal_data={"image": {"pixel_values": [1]}} if image else None,
    )


@pytest.mark.parametrize("name", list(_IMAGE_CLASSES))
@pytest.mark.parametrize("source", [True, False], ids=["source", "destination"])
def test_an_image_request_is_declined_per_request(name: str, source: bool) -> None:
    """Both servers reject an image request and set the replay contract for a text request."""
    images = _image_model(name, _core(context_only=source and name == "dep2"))
    ex = _executor(images)
    with pytest.raises(ValueError, match="supports text prompts only"):
        PyExecutor._configure_csa2_remote_tail(ex, _request(source, image=True))
    text = _request(source, image=False)
    PyExecutor._configure_csa2_remote_tail(ex, text)
    assert text.py_csa2_remote_tail_mode == ("source" if source else "destination")
    assert text.py_csa2_remote_tail_start == _PROMPT - _WINDOW
