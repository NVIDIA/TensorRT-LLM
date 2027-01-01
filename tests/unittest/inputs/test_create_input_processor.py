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
"""Tests for how `create_input_processor` resolves a model's input processor."""

from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import tensorrt_llm._torch.model_config as model_config_mod
import tensorrt_llm._torch.modeling_v2._router_index as router_index_mod
import tensorrt_llm._torch.models as models_mod
from tensorrt_llm._torch.models.modeling_multimodal_utils import (
    find_input_mm_embeds,
    get_multimodal_embeddings,
)
from tensorrt_llm.inputs.multimodal import MultimodalItemMetadata, MultimodalRuntimeData
from tensorrt_llm.inputs.registry import (
    INPUT_PROCESSOR_REGISTRY,
    BaseMultimodalInputProcessor,
    DefaultInputProcessor,
    create_input_processor,
)
from tensorrt_llm.llmapi.llm import LLM, BaseLLM
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


class _FakeVisionLanguageModel:
    """Stand-in model class that the fake architecture lookup resolves to."""

    @staticmethod
    def encode_multimodal_inputs(batch) -> torch.Tensor:
        (request,) = batch
        images = request.multimodal_data["image"]["pixels"]
        return torch.cat([image[image > 0] for image in images]).reshape(-1, 1)


class _FakeTextOnlyModel:
    """Stand-in registered model class with no registered input processor."""


class _RecordingInputProcessor:
    """Registered input processor that records its constructor arguments."""

    def __init__(self, model_path, config, tokenizer, **kwargs) -> None:
        self.model_path = model_path
        self.config = config
        self.tokenizer = tokenizer
        self.kwargs = kwargs


@pytest.fixture
def config_loads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Register a fake model processor and record every Hugging Face config load."""
    loads: list[str] = []
    pretrained_config = SimpleNamespace(architectures=["FakeForConditionalGeneration"])

    def _from_pretrained(_cls, model_path, trust_remote_code=False, **_kwargs):
        loads.append(model_path)
        return SimpleNamespace(pretrained_config=pretrained_config)

    monkeypatch.setattr(
        model_config_mod.ModelConfig, "from_pretrained", classmethod(_from_pretrained)
    )
    monkeypatch.setattr(model_config_mod, "hf_remote_code_lock", nullcontext)
    monkeypatch.setattr(
        models_mod,
        "get_model_architecture",
        lambda config: (_FakeVisionLanguageModel, config.architectures[0]),
    )
    monkeypatch.setitem(
        INPUT_PROCESSOR_REGISTRY._input_processors_cls_by_model_type,
        _FakeVisionLanguageModel,
        _RecordingInputProcessor,
    )
    return loads


def _fail_config_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the Hugging Face config load raise after `config_loads` records it."""
    record_load = model_config_mod.ModelConfig.from_pretrained

    def _from_pretrained(_cls, model_path, trust_remote_code=False, **kwargs):
        record_load(model_path, trust_remote_code=trust_remote_code, **kwargs)
        raise ValueError("unreadable config")

    monkeypatch.setattr(
        model_config_mod.ModelConfig, "from_pretrained", classmethod(_from_pretrained)
    )


def _unregister_architecture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the architecture lookup report an unregistered model."""

    def _get_model_architecture(_config):
        raise RuntimeError("unregistered model")

    monkeypatch.setattr(models_mod, "get_model_architecture", _get_model_architecture)


def _resolve_to_model_without_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve to a model class without a registered processor, as a text-only root does."""
    monkeypatch.setattr(
        models_mod,
        "get_model_architecture",
        lambda config: (_FakeTextOnlyModel, config.architectures[0]),
    )


@pytest.mark.parametrize("checkpoint_format", ["HF", "MX"])
def test_create_input_processor_uses_registered_processor_for_hf_format_checkpoints(
    config_loads: list[str],
    checkpoint_format: str,
) -> None:
    """HF and MX checkpoints both resolve the model's registered input processor.

    MX loads Hugging Face-format checkpoints, so a vision-language model loaded
    through MX must get the same processor as the plain Hugging Face load.
    """
    tokenizer = object()

    processor = create_input_processor("/ckpt", tokenizer, checkpoint_format)

    assert isinstance(processor, _RecordingInputProcessor)
    assert processor.model_path == "/ckpt"
    assert processor.tokenizer is tokenizer
    assert processor.config.architectures == ["FakeForConditionalGeneration"]
    assert config_loads == ["/ckpt"]


def test_full_request_encoder_accepts_preprocessed_refs_without_output_lengths(
    config_loads, monkeypatch
) -> None:
    class RefsOnlyProcessor(BaseMultimodalInputProcessor):
        processor = SimpleNamespace(mm_token_ids=torch.tensor([9]))
        tokenizer = config = None
        dtype = torch.float32

        def call_with_text_prompt(self, inputs, sampling_params):
            pixels = inputs["multi_modal_data"]["image"]
            return [1, 9, 9, 9, 9, 9, 2], {"multimodal_data": {"image": {"pixels": pixels}}}

        def get_mm_item_metadata(self, prompt_token_ids, multimodal_data, mm_item_order=None):
            return MultimodalItemMetadata([("image", 0), ("image", 1)])

    monkeypatch.setitem(
        INPUT_PROCESSOR_REGISTRY._input_processors_cls_by_model_type,
        _FakeVisionLanguageModel,
        RefsOnlyProcessor,
    )
    llm = object.__new__(LLM)
    llm.shutdown = Mock()
    processor = create_input_processor("/ckpt", None)
    assert isinstance(processor, RefsOnlyProcessor)
    processor.multimodal_hashing_supported = False
    llm.input_processor = processor
    llm._encode_only = False
    llm._hf_model_config = llm._post_processor_hook = None
    llm.args = SimpleNamespace(
        mm_encoder_only=False,
        disable_mm_encoder=False,
        multimodal_config=None,
        return_perf_metrics=False,
        kv_cache_config=SimpleNamespace(enable_block_reuse=False),
    )
    llm._executor = Mock()
    llm._executor.is_shutdown.return_value = False
    llm._prepare_sampling_params = Mock(return_value=SamplingParams(max_tokens=1))
    llm._check_arguments = Mock()
    raw = {
        "prompt": "<image><image>",
        "multi_modal_data": {"image": [torch.tensor([[10, 11, 0]]), torch.tensor([[20, 21, 22]])]},
    }

    for inputs in (raw, llm.preprocess(raw)):
        llm.generate_async(inputs)
        request = llm._executor.generate_async.call_args.kwargs["multimodal_params"]
        request.to_tensor("multimodal_data")
        assert request.item_metadata == MultimodalItemMetadata([("image", 0), ("image", 1)])
        # The middle chunk contains the last embedding of one image and the first of the next.
        cumsum = request.multimodal_data["multimodal_embed_mask_cumsum"]
        request.multimodal_runtime = MultimodalRuntimeData(2, 4, cumsum)
        embeddings = get_multimodal_embeddings(
            _FakeVisionLanguageModel.encode_multimodal_inputs, [request]
        )
        assert embeddings[0].flatten().tolist() == [10, 11, 20, 21, 22]
        assert find_input_mm_embeds(embeddings, [request])[0].flatten().tolist() == [11, 20]


def test_raw_media_is_rejected_before_input_processing(tmp_path, monkeypatch):
    monkeypatch.setattr(BaseLLM, "_build_model", lambda self: None)
    with BaseLLM(
        model=tmp_path, backend="pytorch", gpus_per_node=1, disable_mm_encoder=True
    ) as llm:
        llm._tokenizer = None
        llm.input_processor = Mock(
            spec=BaseMultimodalInputProcessor, side_effect=AssertionError("processor ran")
        )
        sampling = SamplingParams(end_id=2)
        request = {"prompt": "<image>", "multi_modal_data": {"image": [torch.ones(3, 4, 4)]}}
        with pytest.raises(ValueError, match="runs no multimodal encoder"):
            llm.preprocess(request, sampling)
        assert llm.preprocess([1], sampling).prompt_token_ids == [1]
        llm.input_processor.assert_not_called()


@pytest.mark.parametrize("checkpoint_format", ["HF", "MX"])
@pytest.mark.parametrize(
    "cause_fallback",
    [
        pytest.param(_fail_config_load, id="config-load-fails"),
        pytest.param(_unregister_architecture, id="unregistered-architecture"),
        pytest.param(_resolve_to_model_without_processor, id="no-registered-processor"),
    ],
)
def test_create_input_processor_falls_back_to_default_for_hf_format_checkpoints(
    config_loads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_format: str,
    cause_fallback: Callable[[pytest.MonkeyPatch], None],
) -> None:
    """HF and MX checkpoints fall back to `DefaultInputProcessor` when no processor resolves.

    That happens when the Hugging Face config fails to load, when the
    architecture is not registered, and when the registered model, such as a
    text-only root, has no registered input processor. The fallback keeps the
    caller's tokenizer.
    """
    cause_fallback(monkeypatch)
    tokenizer = object()

    processor = create_input_processor("/ckpt", tokenizer, checkpoint_format)

    assert type(processor) is DefaultInputProcessor
    assert processor.tokenizer is tokenizer
    assert config_loads == ["/ckpt"]


@pytest.mark.parametrize("checkpoint_format", [None, "custom"])
def test_create_input_processor_skips_hf_config_for_other_formats(
    config_loads: list[str],
    checkpoint_format: str | None,
) -> None:
    """Formats without a Hugging Face config fall back to `DefaultInputProcessor`."""
    tokenizer = object()

    processor = create_input_processor("/ckpt", tokenizer, checkpoint_format)

    assert type(processor) is DefaultInputProcessor
    assert processor.tokenizer is tokenizer
    assert config_loads == []


@pytest.mark.parametrize("capability", [None, False, True])
@pytest.mark.parametrize("enabled", [None, False, True])
def test_vision_gpu_normalize_requires_model_opt_in(
    config_loads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capability: bool | None,
    enabled: bool | None,
) -> None:
    if capability is not None:
        monkeypatch.setattr(
            _FakeVisionLanguageModel, "supports_vision_gpu_normalize", capability, raising=False
        )
    options = {} if enabled is None else {"vision_gpu_normalize": enabled}
    processor = create_input_processor("/ckpt", object(), **options)
    assert isinstance(processor, _RecordingInputProcessor)
    if enabled is None:
        assert "vision_gpu_normalize" not in processor.kwargs
    else:
        assert processor.kwargs["vision_gpu_normalize"] is (enabled and capability is True)


@pytest.mark.parametrize("checkpoint_format", ["HF", "mistral"])
@pytest.mark.parametrize("capability", [None, False, True])
@pytest.mark.parametrize("enabled", [None, False, True])
def test_vision_gpu_normalize_uses_processor_opt_in_without_model_class(
    config_loads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_format: str,
    capability: bool | None,
    enabled: bool | None,
) -> None:
    from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import MistralConfigLoader

    def _get_model_architecture(_config):
        raise RuntimeError("unregistered model")

    monkeypatch.setattr(models_mod, "get_model_architecture", _get_model_architecture)
    monkeypatch.setattr(
        MistralConfigLoader,
        "load",
        lambda self, path: SimpleNamespace(
            pretrained_config=SimpleNamespace(architectures=["FakeForConditionalGeneration"])
        ),
    )
    monkeypatch.setattr(
        router_index_mod, "modeling_v2_input_processor", lambda config: _RecordingInputProcessor
    )
    if capability is not None:
        monkeypatch.setattr(
            _RecordingInputProcessor, "supports_vision_gpu_normalize", capability, raising=False
        )
    options = {} if enabled is None else {"vision_gpu_normalize": enabled}
    processor = create_input_processor(
        "/ckpt", object(), checkpoint_format=checkpoint_format, **options
    )
    assert isinstance(processor, _RecordingInputProcessor)
    if enabled is None:
        assert "vision_gpu_normalize" not in processor.kwargs
    else:
        assert processor.kwargs["vision_gpu_normalize"] is (enabled and capability is True)


@pytest.mark.parametrize("supports_cache", [False, True])
def test_mistral_native_processor_honors_tokenization_cache_and_skips_remote_lock(
    monkeypatch: pytest.MonkeyPatch,
    supports_cache: bool,
) -> None:
    from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import MistralConfigLoader

    lock_calls: list[str] = []

    def _forbid_lock():
        lock_calls.append("locked")
        return nullcontext()

    class _MistralV2Processor(_RecordingInputProcessor):
        supports_tokenization_cache = supports_cache

    monkeypatch.setattr(model_config_mod, "hf_remote_code_lock", _forbid_lock)
    monkeypatch.setattr(
        MistralConfigLoader,
        "load",
        lambda self, path: SimpleNamespace(
            pretrained_config=SimpleNamespace(
                architectures=["Mistral5FlashForConditionalGeneration"]
            )
        ),
    )
    monkeypatch.setattr(
        router_index_mod, "modeling_v2_input_processor", lambda config: _MistralV2Processor
    )
    processor = create_input_processor(
        "/ckpt",
        object(),
        checkpoint_format="mistral",
        enable_tokenization_cache=True,
    )
    assert isinstance(processor, _MistralV2Processor)
    assert lock_calls == []
    if supports_cache:
        assert processor.kwargs["enable_tokenization_cache"] is True
    else:
        assert "enable_tokenization_cache" not in processor.kwargs
