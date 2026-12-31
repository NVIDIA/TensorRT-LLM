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
"""Unit + E2E tests for the Gemma4 multimodal model components.

Tier 0/1 (no LLM_MODELS_ROOT needed, GPU only):
  - ``TestGemma4VisionTower`` — refactored TRT-LLM ``Gemma4VisionModel``
    (Option B: ``Gemma4VisionAttention`` inherits ``Attention`` base, vision
    runs through the TRTLLM attention backend, weights load via fused
    ``qkv_proj`` + clamp-buffer remap).
  - ``TestGemma4MultimodalEmbedder`` — RMSNorm + projection parity vs HF.
  - ``TestGemma4ForConditionalGeneration`` — wrapper instantiation; verifies
    that ``vision_tower`` is the refactored class (not HF ``AutoModel``).

Tier 2 (LLM_MODELS_ROOT gated, real tokenizer/processor):
  - ``TestGemma4InputProcessor`` — image/audio/video pre-processing.
  - ``TestGemma4MultimodalE2E`` — full LLM+vision context/decode execution via the
    shared ``TestModelingMultimodal`` skeleton (image / multi-image modalities).

Audio-side tests (``TestGemma4InputProcessor.test_audio_*``) are intentionally
left unchanged — audio tower refactor (Conformer migration) is a follow-up.
"""

from __future__ import annotations

import itertools
import os
import unittest
import weakref
from copy import deepcopy
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Type
from unittest import mock

import numpy as np
import pytest
import torch
from PIL import Image

# Gemma4 requires transformers>=5.5.0 (native Gemma4 config/model classes).
pytest.importorskip(
    "transformers", minversion="5.5.0", reason="Gemma4 requires transformers>=5.5.0"
)

from transformers import Gemma4Config, Gemma4TextConfig, Gemma4VisionConfig  # noqa: E402
from transformers import Gemma4ForConditionalGeneration as HFGemma4ForConditionalGeneration
from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor  # noqa: E402
from transformers.models.gemma4.modeling_gemma4 import (  # noqa: E402
    Gemma4MultimodalEmbedder as HFGemma4MultimodalEmbedder,
)
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4VisionModel as HFGemma4VisionModel,  # noqa: E402
)
from transformers.models.gemma4.video_processing_gemma4 import Gemma4VideoProcessor  # noqa: E402

from tensorrt_llm._torch.model_config import ModelConfig  # noqa: E402
from tensorrt_llm._torch.models.modeling_gemma4_unified import (  # noqa: E402
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedImageProcessor,
    Gemma4UnifiedInputProcessor,
    Gemma4UnifiedProcessorShim,
    Gemma4UnifiedVideoProcessor,
)
from tensorrt_llm._torch.models.modeling_gemma4_vision import Gemma4VisionModel  # noqa: E402
from tensorrt_llm._torch.models.modeling_gemma4mm import (  # noqa: E402
    Gemma4ForConditionalGeneration,
    Gemma4InputProcessor,
    Gemma4MultimodalEmbedder,
    Gemma4MultimodalModelBase,
)
from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin  # noqa: E402
from tensorrt_llm._torch.models.modeling_multimodal_utils import (  # noqa: E402
    VisionNormalization,
    find_input_mm_embeds,
    get_multimodal_embeddings,
    vision_normalization_from_processor,
)
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (  # noqa: E402
    enable_breakable_cuda_graph,
)
from tensorrt_llm._torch.utils import model_extra_attrs  # noqa: E402
from tensorrt_llm.inputs.multimodal import (  # noqa: E402
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalInput,
    MultimodalItemMetadata,
    MultimodalParams,
    MultimodalRuntimeData,
)
from tensorrt_llm.llmapi.llm_args import MultimodalConfig  # noqa: E402
from tensorrt_llm.mapping import Mapping  # noqa: E402

# ---------------------------------------------------------------------------
# Small configs for unit-level tests
# ---------------------------------------------------------------------------

# Real Gemma4 vision dims scaled down for speed. ``head_dim`` is the floor
# imposed by MMHA (kernel rejects head_dim < 32). Keep hidden_size = heads *
# head_dim so the fused ``qkv_proj`` shape stays consistent.
SMALL_VISION_CONFIG = {
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 32,
    "hidden_activation": "gelu_pytorch_tanh",
    "rms_norm_eps": 1e-6,
    "patch_size": 16,
    "pooling_kernel_size": 3,
    "position_embedding_size": 1024,
    "use_clipped_linears": False,
    "standardize": True,
    "model_type": "gemma4_vision",
}

SMALL_TEXT_CONFIG = {
    "model_type": "gemma4_text",
    "vocab_size": 1024,
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "global_head_dim": 32,
    "num_global_key_value_heads": 2,
    "hidden_activation": "gelu_pytorch_tanh",
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-6,
    "sliding_window": 128,
    "attention_k_eq_v": False,
    "enable_moe_block": False,
    "num_kv_shared_layers": 0,
    "hidden_size_per_layer_input": 0,
    "use_double_wide_mlp": False,
    "final_logit_softcapping": None,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": True,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {"rope_type": "default", "rope_theta": 10000.0},
    },
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_multimodal_embeds", [False, True])
def test_gemma4_breakable_inputs_preserve_per_layer_token_ids(use_multimodal_embeds):
    model = Gemma4MultimodalModelBase.__new__(Gemma4MultimodalModelBase)
    torch.nn.Module.__init__(model)
    embedding = torch.nn.Embedding(16, 4)
    model.llm = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=embedding, hidden_size_per_layer_input=4)
    )
    input_ids = torch.tensor([1, 7, 2])
    safe_input_ids = torch.tensor([1, 0, 2]) if use_multimodal_embeds else None
    inputs_embeds = torch.randn(3, 4) if use_multimodal_embeds else None
    inputs = {
        "input_ids": None if use_multimodal_embeds else input_ids,
        "inputs_embeds": inputs_embeds,
        "ple_input_ids": safe_input_ids,
    }

    prepared = model.prepare_breakable_cuda_graph_inputs(inputs)

    assert prepared is not inputs
    assert prepared["input_ids"] is None
    expected_ids = safe_input_ids if use_multimodal_embeds else input_ids
    assert prepared["ple_input_ids"] is expected_ids
    if use_multimodal_embeds:
        assert prepared["inputs_embeds"] is inputs_embeds
    else:
        assert inputs["input_ids"] is input_ids
        assert inputs["ple_input_ids"] is None
        torch.testing.assert_close(prepared["inputs_embeds"], embedding(input_ids), atol=0, rtol=0)


class _Gemma4EncoderCacheHarness(Gemma4MultimodalModelBase):
    """Lightweight Gemma4 encoder-cache harness without model weights."""

    supports_encoder_cache = True
    encode_multimodal_inputs = Gemma4ForConditionalGeneration.encode_multimodal_inputs

    def __init__(self, embedding_dim: int = 12) -> None:
        self.model_config = ModelConfig(
            multimodal_config=MultimodalConfig(encoder_cache_max_bytes=4096)
        )
        self._embedding_dim = embedding_dim
        self.encoder_calls = 0
        self.audio_tower = None
        self.embed_audio = object()
        self._initialize_multimodal_encoder_cache(4096)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def embedding_dtype(self) -> torch.dtype:
        return torch.float32

    def _get_image_features(self, pixel_values: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        self.encoder_calls += 1
        return torch.full(
            (pixel_values.shape[0] * 2, self.embedding_dim),
            float(self.encoder_calls),
            dtype=self.embedding_dtype,
        )

    def _get_audio_features(
        self, audio_features: torch.Tensor, audio_features_mask: torch.Tensor | None
    ) -> torch.Tensor:
        self.encoder_calls += 1
        return torch.full(
            (audio_features.shape[0] * 2, self.embedding_dim),
            float(self.encoder_calls),
            dtype=self.embedding_dtype,
        )


class _Gemma4FrameEncoder(_Gemma4EncoderCacheHarness):
    """Emit two embeddings per frame, each containing its first pixel value."""

    def __init__(self):
        super().__init__(embedding_dim=1)
        self.frames_per_call = []

    def _get_image_features(self, pixel_values: torch.Tensor, **kwargs) -> torch.Tensor:
        self.frames_per_call.append(len(pixel_values))
        return pixel_values[:, 0, :1].repeat_interleave(2, dim=0)


def _make_keyed_image_param(
    item_hashes: list[list[int]] | None = None,
) -> MultimodalParams:
    if item_hashes is None:
        item_hashes = [[1, 2, 3, 4, 5, 6, 7, 8]]
    item_count = len(item_hashes)
    embedding_lengths = [2] * item_count
    pixel_values = torch.arange(item_count, dtype=torch.float32).reshape(item_count, 1, 1)
    image_position_ids = torch.arange(item_count * 2).reshape(item_count, 1, 2)
    return MultimodalParams(
        multimodal_input=MultimodalInput(
            multimodal_hashes=item_hashes,
            multimodal_positions=[0] * item_count,
            multimodal_lengths=embedding_lengths,
        ),
        multimodal_data={
            "image": {
                "pixel_values": pixel_values,
                "image_position_ids": image_position_ids,
                "image_seq_lens": [1] * item_count,
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("image", i) for i in range(len(embedding_lengths))],
                output_embedding_lengths=embedding_lengths,
            ),
        },
        multimodal_runtime=MultimodalRuntimeData(
            embed_mask_cumsum=torch.arange(1, sum(embedding_lengths) + 1, dtype=torch.int64),
            past_seen_token_num=0,
            chunk_end_pos=sum(embedding_lengths),
        ),
    )


def _make_keyed_video_param(
    videos: list[list[int]], processor: Gemma4InputProcessor
) -> MultimodalParams:
    embedding_lengths = [2 * len(frames) for frames in videos]
    pixels = torch.tensor([value for frames in videos for value in frames], dtype=torch.float32)
    data = {
        "video": {
            "pixel_values": pixels.reshape(-1, 1, 1).expand(-1, 18, 1),
            "image_position_ids": torch.zeros(len(pixels), 18, 2, dtype=torch.long),
            "image_seq_lens": [18] * len(pixels),
            "num_frames": [len(frames) for frames in videos],
        },
    }
    data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = processor.get_mm_item_metadata([], data)
    return MultimodalParams(
        multimodal_input=MultimodalInput(
            multimodal_hashes=[[frames[0]] * 8 for frames in videos],
            multimodal_positions=list(accumulate(embedding_lengths[:-1], initial=0)),
            multimodal_lengths=embedding_lengths,
        ),
        multimodal_data=data,
        multimodal_runtime=MultimodalRuntimeData(
            embed_mask_cumsum=torch.arange(1, sum(embedding_lengths) + 1, dtype=torch.int64),
            past_seen_token_num=0,
            chunk_end_pos=sum(embedding_lengths),
        ),
    )


def _make_keyed_audio_param(item_hashes: list[list[int]]) -> MultimodalParams:
    item_count = len(item_hashes)
    embedding_lengths = [2] * item_count
    return MultimodalParams(
        multimodal_input=MultimodalInput(
            multimodal_hashes=item_hashes,
            multimodal_positions=[0] * item_count,
            multimodal_lengths=embedding_lengths,
        ),
        multimodal_data={
            "audio": {
                "audio_features": torch.arange(item_count * 2).reshape(item_count, 1, 2),
                "audio_features_mask": torch.ones(item_count, 1),
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("audio", i) for i in range(len(embedding_lengths))],
                output_embedding_lengths=embedding_lengths,
            ),
        },
        multimodal_runtime=MultimodalRuntimeData(
            embed_mask_cumsum=torch.arange(1, sum(embedding_lengths) + 1, dtype=torch.int64),
            past_seen_token_num=0,
            chunk_end_pos=sum(embedding_lengths),
        ),
    )


def _make_item_input_processor(
    *,
    image_soft_tokens: int = 280,
    video_soft_tokens: int = 70,
    num_frames: int = 32,
    audio_seq_length: int | None = None,
) -> Gemma4InputProcessor:
    """Build a Gemma4 input processor from HF processor configs alone, without model files."""
    processor = Gemma4InputProcessor.__new__(Gemma4InputProcessor)
    processor._config = SimpleNamespace(
        vision_config=SimpleNamespace(pooling_kernel_size=3),
        audio_config=None if audio_seq_length is None else SimpleNamespace(),
    )
    processor._image_processor = Gemma4ImageProcessor(max_soft_tokens=image_soft_tokens)
    processor._processor = SimpleNamespace(
        image_processor=processor._image_processor,
        video_processor=Gemma4VideoProcessor(
            max_soft_tokens=video_soft_tokens, num_frames=num_frames
        ),
        audio_seq_length=audio_seq_length,
        feature_extractor=SimpleNamespace(feature_size=128),
    )
    processor._dtype = torch.bfloat16
    return processor


def _with_item_metadata(multimodal_data: dict, processor: Gemma4InputProcessor) -> MultimodalParams:
    """Attach encoder item metadata the way the input-processor wrapper does."""
    metadata = processor.get_mm_item_metadata([], multimodal_data)
    multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = metadata
    return MultimodalParams(multimodal_data=multimodal_data)


def _make_normalization_processor(image_processor, dtype=torch.bfloat16, *, manual=False):
    processor = Gemma4InputProcessor.__new__(Gemma4InputProcessor)
    processor._image_processor = image_processor
    processor._processor = None
    processor._dtype = dtype
    processor._vision_gpu_normalize = True
    processor._tokenizer = lambda *args, **kwargs: {"input_ids": torch.tensor([[1]])}
    if image_processor is not None and not manual:

        def process(*, text, images, return_tensors, **kwargs):
            output = image_processor(images=images, return_tensors=return_tensors, **kwargs)
            output["input_ids"] = torch.tensor([[1]])
            return output

        processor._processor = process
    return processor


def _single_item_data(modality, bucket, output_length):
    return {
        modality: bucket,
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
            [(modality, 0)], output_embedding_lengths=[output_length]
        ),
    }


def _encode_normalization_buckets(buckets, modality="image"):
    model = SimpleNamespace(
        _get_image_features=lambda **kwargs: kwargs["pixel_values"].flatten(0, 1),
        embed_audio=None,
    )
    params = [
        MultimodalParams(
            multimodal_data=_single_item_data(
                modality, bucket, bucket["pixel_values"].flatten(0, 1).shape[0]
            )
        )
        for bucket in buckets
    ]
    return Gemma4MultimodalModelBase.encode_multimodal_inputs(model, params)


def _processed_video_data(video_processor):
    processor = _make_normalization_processor(None)
    processor._processor = SimpleNamespace(video_processor=video_processor)
    frames = [Image.new("RGB", (96, 48))] * 2
    _, output = processor.call_with_text_prompt(
        {"prompt": "<|video|>", "multi_modal_data": {"video": [frames]}}, None
    )
    return output["multimodal_data"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("video_class", [Gemma4VideoProcessor, Gemma4UnifiedVideoProcessor])
def test_gemma4_video_prompt_uses_source_times(
    video_class: type[Gemma4VideoProcessor] | type[Gemma4UnifiedVideoProcessor],
) -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.inputs.video import VideoSamplingSpec, VideoSource, plan_video_frames

    processor = _make_normalization_processor(None)
    processor._processor = SimpleNamespace(video_processor=video_class(do_resize=False))
    processor._tokenizer = mock.Mock(wraps=processor._tokenizer)

    def select(component, total: int, fps: float | None, cap: int, clip: bool = False) -> list[int]:
        source = VideoSource(total, fps, available=tuple(range(total)) if clip else None)
        sampler = processor.video_frame_sampler
        return plan_video_frames(component, sampler, VideoSamplingSpec(), source, cap)

    # At a four-frame budget, the uniform half-open sample ends at 75% of the source.
    indices = select(processor._video_processor, 120, 10.0, 4)
    assert indices == [0, 30, 60, 90]
    fps_component = video_class(num_frames=None, fps=1)
    assert select(fps_component, 240, 30.0, 10) == list(range(0, 240, 30))
    # A rate needs the source clock. A clip without one keeps its frames.
    assert select(fps_component, 12, None, 12, clip=True) == list(range(12))
    with pytest.raises(ValueError, match="fps"):
        select(fps_component, 240, None, 10)
    frames = [Image.new("RGB", (96, 48))] * len(indices)
    video = VideoData(frames, {"fps": 10.0, "total_num_frames": 120, "frames_indices": indices})
    processor.call_with_text_prompt(
        {
            "prompt": "<|video|>",
            "multi_modal_data": {"video": [video]},
            "mm_processor_kwargs": {"num_frames": 2},
        },
        None,
    )
    assert processor._tokenizer.call_args.args[0].split()[::2] == [
        "00:00",
        "00:03",
        "00:06",
        "00:09",
    ]


@pytest.mark.cpu_only
def test_gemma4_full_predecoded_video_uses_selected_frame_count() -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_normalization_processor(None)
    processor._processor = SimpleNamespace(video_processor=Gemma4VideoProcessor(do_resize=False))
    processor._tokenizer = mock.Mock(wraps=processor._tokenizer)
    frames = [Image.new("RGB", (96, 48))] * 20
    media = {"video": [VideoData(frames, {"fps": 2.0})]}
    _, output = processor.call_with_text_prompt(
        {
            "prompt": "<|video|>",
            "multi_modal_data": media,
            "mm_processor_kwargs": {"num_frames": 4},
        },
        None,
    )
    data = output["multimodal_data"]
    video = data["video"]
    assert video["num_frames"] == [4]
    assert len(video["pixel_values"]) == len(video["image_position_ids"]) == 4
    prompt = processor._tokenizer.call_args.args[0]
    assert prompt.split()[::2] == ["00:00", "00:02", "00:05", "00:07"]
    metadata = _make_item_input_processor().get_mm_item_metadata([], data)
    assert metadata is not None
    assert list(metadata.output_embedding_lengths) == [prompt.count("<|video|>")]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "metadata",
    [{}, {"fps": 10.0, "total_num_frames": 40, "frames_indices": list(range(40))}],
    ids=["no-metadata", "complete-loader-record"],
)
def test_gemma4_complete_video_uses_checkpoint_frame_count(metadata: dict) -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_normalization_processor(None)
    processor._processor = SimpleNamespace(video_processor=Gemma4VideoProcessor(do_resize=False))
    video = VideoData([Image.new("RGB", (96, 48))] * 40, metadata)
    _, output = processor.call_with_text_prompt(
        {"prompt": "<|video|>", "multi_modal_data": {"video": [video]}}, None
    )
    # The checkpoint samples 32 frames from a complete clip unless the request disables sampling.
    assert output["multimodal_data"]["video"]["num_frames"] == [32]


@pytest.mark.cpu_only
@pytest.mark.parametrize("io_frames", [10, 40])
def test_gemma4_selector_follows_checkpoint_disabled_sampling(io_frames: int) -> None:
    from tensorrt_llm.inputs.media_io import _select_video_frame_indices
    from tensorrt_llm.inputs.registry import INPUT_PROCESSOR_REGISTRY

    processor = _make_normalization_processor(None)
    processor._processor = SimpleNamespace(
        video_processor=Gemma4VideoProcessor(do_sample_frames=False, num_frames=32)
    )

    def loaded_indices(mm_processor_kwargs: dict | None) -> list[int]:
        selector = INPUT_PROCESSOR_REGISTRY.video_frame_selector(processor, mm_processor_kwargs)
        # A 40-frame source at 10 FPS, loaded with an I/O cap of io_frames frames.
        return _select_video_frame_indices(40, 10.0, io_frames, 0, selector)

    # Without a request override, the checkpoint's disabled sampling keeps the loader schedule.
    assert loaded_indices(None) == loaded_indices({"do_sample_frames": False})


@pytest.mark.cpu_only
def test_gemma4_video_requires_frame_counts():
    data = _processed_video_data(Gemma4VideoProcessor(max_soft_tokens=70, do_resize=False))
    _with_item_metadata(data, _make_item_input_processor())
    model = Gemma4ForConditionalGeneration.__new__(Gemma4ForConditionalGeneration)
    model.validate_multimodal_request_data(data)
    assert data["video"].pop("num_frames") == [2]
    with pytest.raises(ValueError, match="num_frames"):
        model.validate_multimodal_request_data(data)


@pytest.mark.cpu_only
def test_gemma4_videos_keep_their_delivered_frame_counts() -> None:
    processor = _make_normalization_processor(None)
    processor._processor = SimpleNamespace(video_processor=Gemma4VideoProcessor(do_resize=False))
    frame = Image.new("RGB", (96, 48))
    videos = [[frame] * 4, [frame] * 2]
    _, output = processor.call_with_text_prompt(
        {"prompt": "<|video|> and <|video|>", "multi_modal_data": {"video": videos}}, None
    )
    video = output["multimodal_data"]["video"]
    assert video["num_frames"] == [4, 2]
    assert len(video["pixel_values"]) == len(video["image_position_ids"]) == 6


@pytest.mark.cpu_only
@pytest.mark.parametrize("modality", ["image", "video"])
def test_unified_vision_requires_position_ids(modality):
    if modality == "image":
        processor = _make_normalization_processor(
            Gemma4UnifiedImageProcessor(max_soft_tokens=70, do_resize=False)
        )
        _, output = processor.call_with_text_prompt(
            {"prompt": "<|image|>", "multi_modal_data": {"image": [Image.new("RGB", (96, 48))]}},
            None,
        )
        data = output["multimodal_data"]
    else:
        data = _processed_video_data(Gemma4UnifiedVideoProcessor(do_resize=False))
    _with_item_metadata(data, object.__new__(Gemma4UnifiedInputProcessor))
    model = Gemma4UnifiedForConditionalGeneration.__new__(Gemma4UnifiedForConditionalGeneration)
    model.validate_multimodal_request_data(data)
    del data[modality]["image_position_ids"]
    with pytest.raises(ValueError, match="image_position_ids"):
        model.validate_multimodal_request_data(data)


@pytest.mark.cpu_only
def test_prepared_gemma4_shape_groups_preserve_order_and_dtype():
    # BF16 rounds 257 to 256 if the compatible FP32 input is not taken into account.
    model = SimpleNamespace(
        _get_image_features=lambda pixel_values, **_: (pixel_values + 256).flatten(0, 1)
    )
    params = []
    for modality, values, dtype, seq_lens in (
        ("image", [1, 2], torch.bfloat16, [2]),
        ("video", [3, 4], torch.float32, torch.tensor([1, 1])),
        ("image", [5], torch.float32, None),
        ("image", [6, 7], torch.float32, (2,)),
    ):
        data = {
            "pixel_values": torch.tensor(values, dtype=dtype).reshape(1, -1, 1),
            "image_seq_lens": seq_lens,
        }
        if modality == "video":
            data["pixel_values"] = data["pixel_values"].reshape(2, 1, 1)
            data["num_frames"] = [2]
        params.append(
            MultimodalParams(multimodal_data=_single_item_data(modality, data, len(values)))
        )

    result = Gemma4MultimodalModelBase.encode_multimodal_inputs(model, params)

    torch.testing.assert_close(result[:, 0], torch.arange(257, 264, dtype=torch.float32))


@pytest.mark.cpu_only
def test_prepared_gemma4_inline_audio_encoder_capacity():
    processor = _make_item_input_processor(audio_seq_length=750)
    model = Gemma4ForConditionalGeneration.__new__(Gemma4ForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model_config = SimpleNamespace(
        extra_attrs={"encoder_max_num_tokens": 750, "encoder_batch_size": 8}
    )
    model.model_dtype = torch.bfloat16
    model.embed_audio = torch.nn.Identity()
    model.embed_audio.embedding_projection = torch.nn.Linear(1, 1)
    model.audio_tower = mock.Mock(
        side_effect=lambda features: SimpleNamespace(last_hidden_state=features[:, ::4])
    )
    clips = torch.arange(8 * 3000, dtype=torch.float32).reshape(8, 3000, 1)

    def request(clip):
        param = _with_item_metadata({"audio": {"audio_features": clip}}, processor)
        param.multimodal_runtime = MultimodalRuntimeData(0, 750, torch.arange(1, 751))
        return param

    expected = torch.cat(
        [model._get_or_encode_multimodal_embeddings([request(clip)]) for clip in clips.split(1)]
    )
    model.audio_tower.reset_mock()
    actual = model._get_or_encode_multimodal_embeddings([request(clip) for clip in clips.split(1)])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert max(call.args[0][:, ::4].numel() for call in model.audio_tower.call_args_list) <= 750


def test_unified_audio_batch_matches_single_masked_clips():
    model = Gemma4UnifiedForConditionalGeneration.__new__(Gemma4UnifiedForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model_dtype = torch.bfloat16
    model.embed_audio = Gemma4MultimodalEmbedder(32, 32, dtype=model.model_dtype).cuda()
    model.embed_audio.load_weights({"embedding_projection.weight": torch.eye(32)})
    frames = torch.arange(6 * 32, device="cuda", dtype=model.model_dtype).reshape(2, 3, 32)
    masks = torch.tensor([[True, False, True], [False, True, True]])
    clips = [(frames[0], masks[0]), (frames[1, :1], masks[0, :1]), (frames[1:], masks[1:])]
    processor = Gemma4UnifiedInputProcessor.__new__(Gemma4UnifiedInputProcessor)
    params = [
        _with_item_metadata(
            {"audio": {"audio_features": clip, "audio_features_mask": mask}}, processor
        )
        for clip, mask in clips
    ]
    expected = torch.cat([model._get_audio_features(clip, mask) for clip, mask in clips])
    embeddings = model.encode_multimodal_inputs(params)
    torch.testing.assert_close(embeddings, expected, rtol=0, atol=0)


def _make_vision_normalization() -> VisionNormalization:
    normalization = vision_normalization_from_processor(
        [Image.new("RGB", (1, 1))], Gemma4ImageProcessor(), torch.float32
    )
    assert normalization is not None
    return normalization


@pytest.mark.parametrize("device", [pytest.param("cpu", marks=pytest.mark.cpu_only), "cuda"])
@pytest.mark.parametrize("producer_dtype", [torch.float32, torch.float64])
def test_gemma4_vision_gpu_normalize_unified_shim(device, producer_dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for device normalization exactness")
    image_processor = Gemma4UnifiedImageProcessor(
        max_soft_tokens=70,
        do_resize=False,
        do_normalize=True,
        image_mean=[0.2, 0.4, 0.6],
        image_std=[0.1, 0.3, 0.7],
    )
    tokenizer = mock.Mock(return_value={"input_ids": torch.tensor([[1]])})
    tokenizer.convert_tokens_to_ids.return_value = 1
    processor = _make_normalization_processor(image_processor)
    processor._processor = Gemma4UnifiedProcessorShim(
        feature_extractor=None,
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=None,
    )
    values = np.arange(48 * 48 * 3, dtype=np.uint16).reshape(48, 48, 3) % 256
    inputs = {
        "prompt": "<|image|>",
        "multi_modal_data": {"image": [Image.fromarray(values.astype(np.uint8))]},
    }
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(producer_dtype)
        with mock.patch.object(
            image_processor, "preprocess", wraps=image_processor.preprocess
        ) as preprocess:
            _, output = processor.call_with_text_prompt(inputs, None)
        assert preprocess.call_count == 1
        processor._vision_gpu_normalize = False
        _, baseline = processor.call_with_text_prompt(inputs, None)
    finally:
        torch.set_default_dtype(previous_dtype)
    bucket = output["multimodal_data"]["image"]
    assert bucket["pixel_values"].dtype == torch.uint8
    assert "vision_normalization" in bucket
    expected = baseline["multimodal_data"]["image"]["pixel_values"]
    bucket = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in bucket.items()
    }
    actual = _encode_normalization_buckets([bucket]).reshape(expected.shape).cpu()
    assert torch.equal(actual, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize("processor_class", [Gemma4ImageProcessor, Gemma4UnifiedImageProcessor])
@pytest.mark.parametrize("case", ["off", "gray", "rgba", "float", "tensor", "kwargs", "noop"])
def test_gemma4_vision_gpu_normalize_fallback(processor_class, case):
    image_processor = processor_class(max_soft_tokens=70, do_resize=False)
    processor = _make_normalization_processor(image_processor)
    image = Image.new("RGB", (48, 48))
    inputs = {"prompt": "image", "multi_modal_data": {"image": [image]}}
    if case == "off":
        processor._vision_gpu_normalize = False
    elif case in ("gray", "rgba"):
        inputs["multi_modal_data"]["image"] = [image.convert("L" if case == "gray" else "RGBA")]
    elif case == "float":
        inputs["multi_modal_data"]["image"] = [np.zeros((48, 48, 3), dtype=np.float32)]
    elif case == "tensor":
        inputs["multi_modal_data"]["image"] = [torch.zeros(3, 48, 48, dtype=torch.uint8)]
    elif case == "kwargs":
        inputs["mm_processor_kwargs"] = {"image_mean": [0.5] * 3}
    elif case == "noop":
        image_processor.do_rescale = image_processor.do_normalize = False
    _, output = processor.call_with_text_prompt(inputs, None)
    bucket = output["multimodal_data"]["image"]
    assert "vision_normalization" not in bucket
    processor._vision_gpu_normalize = False
    _, baseline = processor.call_with_text_prompt(inputs, None)
    assert torch.equal(bucket["pixel_values"], baseline["multimodal_data"]["image"]["pixel_values"])


@pytest.mark.cpu_only
@pytest.mark.parametrize("processor_class", [Gemma4ImageProcessor, Gemma4UnifiedImageProcessor])
def test_gemma4_vision_gpu_normalize_mixed_fallback(processor_class):
    image_processor = processor_class(max_soft_tokens=70, do_resize=False)
    processor = _make_normalization_processor(image_processor)
    video_processor = Gemma4VideoProcessor(max_soft_tokens=70, do_resize=False)
    processor._processor.video_processor = video_processor
    frames = np.random.default_rng(42).integers(0, 256, (2, 48, 48, 3), dtype=np.uint8)
    image = Image.fromarray(frames[0])
    inputs = {
        "prompt": "image and <|video|>",
        "multi_modal_data": {"image": [image], "video": [frames]},
    }
    _, output = processor.call_with_text_prompt(inputs, None)
    expected_image = image_processor(images=[image], return_tensors="pt")["pixel_values"]
    expected_video = video_processor(videos=[frames], do_sample_frames=False, return_tensors="pt")[
        "pixel_values_videos"
    ].flatten(0, 1)
    for modality, expected in (("image", expected_image), ("video", expected_video)):
        bucket = output["multimodal_data"][modality]
        assert "vision_normalization" not in bucket
        assert torch.equal(bucket["pixel_values"], expected.to(processor.dtype))
    assert Gemma4ForConditionalGeneration.supports_vision_gpu_normalize
    assert Gemma4UnifiedForConditionalGeneration.supports_vision_gpu_normalize


@pytest.mark.cpu_only
@pytest.mark.parametrize("processor_class", [Gemma4ImageProcessor, Gemma4UnifiedImageProcessor])
def test_gemma4_vision_gpu_normalize_manual_fallback(processor_class):
    processor = _make_normalization_processor(
        processor_class(max_soft_tokens=70, do_resize=False), manual=True
    )
    inputs = {"prompt": "image", "multi_modal_data": {"image": [Image.new("RGB", (48, 48))]}}
    _, output = processor.call_with_text_prompt(inputs, None)
    bucket = output["multimodal_data"]["image"]
    assert bucket["pixel_values"].dtype == torch.uint8
    processor._vision_gpu_normalize = False
    _, baseline = processor.call_with_text_prompt(inputs, None)
    expected = baseline["multimodal_data"]["image"]["pixel_values"]
    assert torch.equal(_encode_normalization_buckets([bucket]).reshape(expected.shape), expected)


@pytest.mark.parametrize("device", [pytest.param("cpu", marks=pytest.mark.cpu_only), "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("producer_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("processor_class", [Gemma4ImageProcessor, Gemma4UnifiedImageProcessor])
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {
            "do_normalize": True,
            "image_mean": [0.2, 0.4, 0.6],
            "image_std": [0.1, 0.3, 0.7],
            "rescale_factor": 1 / 127,
        },
        {
            "do_rescale": False,
            "do_normalize": True,
            "image_mean": [1.0, 2.0, 3.0],
            "image_std": [2.0, 3.0, 4.0],
        },
    ],
)
def test_gemma4_vision_gpu_normalize_all_uint8(
    processor_class, settings, dtype, device, producer_dtype
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for device normalization exactness")
    image_processor = processor_class(max_soft_tokens=70, do_resize=False, **settings)
    processor = _make_normalization_processor(image_processor, dtype)
    values = np.arange(48 * 96, dtype=np.uint16).reshape(48, 96) % 256
    image = Image.fromarray(
        np.stack([values, (values + 85) % 256, (values + 171) % 256], -1).astype(np.uint8)
    )
    inputs = {"prompt": "image", "multi_modal_data": {"image": [image]}}
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(producer_dtype)
        _, output = processor.call_with_text_prompt(inputs, None)
        processor._vision_gpu_normalize = False
        _, baseline = processor.call_with_text_prompt(inputs, None)
    finally:
        torch.set_default_dtype(previous_dtype)
    bucket = output["multimodal_data"]["image"]
    assert bucket["pixel_values"].dtype == torch.uint8
    assert "vision_normalization" in bucket
    expected = baseline["multimodal_data"]["image"]["pixel_values"]
    bucket = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in bucket.items()
    }
    actual = _encode_normalization_buckets([bucket]).reshape(expected.shape).cpu()
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)
    # Raw and already-normalized requests can share an encoder call.
    cpu_bucket = {"pixel_values": expected.to(device)}
    mixed = _encode_normalization_buckets([bucket, cpu_bucket]).cpu()
    assert torch.equal(mixed, torch.cat([expected, expected]).flatten(0, 1))


@pytest.mark.parametrize("device", [pytest.param("cpu", marks=pytest.mark.cpu_only), "cuda"])
@pytest.mark.parametrize("processor_class", [Gemma4ImageProcessor, Gemma4UnifiedImageProcessor])
def test_gemma4_vision_gpu_normalize_real_image(processor_class, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for device normalization exactness")
    path = Path(
        os.environ.get(
            "TRTLLM_TEST_IMAGE",
            Path(__file__).parents[3] / "integration/test_input_files/merlion.png",
        )
    )
    if not path.is_file() or path.read_bytes().startswith(
        b"version https://git-lfs.github.com/spec/"
    ):
        pytest.skip("Real-image fixture is not materialized")
    processor = _make_normalization_processor(processor_class(max_soft_tokens=70))
    with Image.open(path) as source:
        image = source.convert("RGB")
    inputs = {"prompt": "image", "multi_modal_data": {"image": [image]}}
    _, output = processor.call_with_text_prompt(inputs, None)
    bucket = output["multimodal_data"]["image"]
    processor._vision_gpu_normalize = False
    _, baseline = processor.call_with_text_prompt(inputs, None)
    expected = baseline["multimodal_data"]["image"]["pixel_values"]
    bucket = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in bucket.items()
    }
    actual = _encode_normalization_buckets([bucket]).reshape(expected.shape).cpu()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", [pytest.param("cpu", marks=pytest.mark.cpu_only), "cuda"])
@pytest.mark.parametrize("producer_dtype", [torch.float32, torch.float64])
def test_gemma4_vision_gpu_normalize_video_uint8(device, producer_dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for device normalization exactness")
    values = torch.arange(3 * 48 * 96, dtype=torch.int64).reshape(3, 48, 96).remainder(256).byte()
    for video_class in (Gemma4VideoProcessor, Gemma4UnifiedVideoProcessor):
        video_processor = video_class(
            max_soft_tokens=70,
            do_resize=False,
            do_normalize=True,
            image_mean=[0.2, 0.4, 0.6],
            image_std=[0.1, 0.3, 0.7],
        )
        frames = [Image.fromarray(values.permute(1, 2, 0).numpy())] * 2
        processor = _make_normalization_processor(None)
        processor._processor = SimpleNamespace(video_processor=video_processor)
        inputs = {"prompt": "<|video|>", "multi_modal_data": {"video": [frames]}}
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(producer_dtype)
            _, raw = processor.call_with_text_prompt(inputs, None)
            processor._vision_gpu_normalize = False
            _, baseline = processor.call_with_text_prompt(inputs, None)
        finally:
            torch.set_default_dtype(previous_dtype)
        bucket = raw["multimodal_data"]["video"]
        assert bucket["pixel_values"].dtype == torch.uint8
        assert "vision_normalization" in bucket
        expected = baseline["multimodal_data"]["video"]["pixel_values"]
        bucket = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in bucket.items()
        }
        actual = (
            _encode_normalization_buckets([bucket], modality="video").reshape(expected.shape).cpu()
        )
        assert torch.equal(actual, expected)


# Mirror the engine's ``encoder_max_num_tokens`` runtime budget. The encoder
# ``AttentionMetadata`` is sized once at load to this maximum; each forward
# re-preps it with the real per-image sequence lengths.
_ENCODER_TEST_MAX_NUM_TOKENS = 8192


def _make_dummy_pixel_input(vision_cfg, B=1, side=6, dtype=torch.float32, device="cuda"):
    """Match the smoke ``gemma4_vision_smoke.py:make_dummy_input`` contract.

    Returns ``(pixel_values, pixel_position_ids, output_length)`` where
    ``output_length = side**2 // pooling_kernel_size**2``.
    """
    N = side * side
    C = vision_cfg.patch_size**2 * 3
    pixel_values = torch.randn(B, N, C, device=device, dtype=dtype)
    pos = (
        torch.stack(
            torch.meshgrid(
                torch.arange(side, device=device),
                torch.arange(side, device=device),
                indexing="ij",
            ),
            dim=-1,
        )
        .reshape(1, -1, 2)
        .expand(B, -1, -1)
        .contiguous()
    )
    output_length = N // (vision_cfg.pooling_kernel_size**2)
    return pixel_values, pos, output_length


def _build_trt_vision_tower(vision_cfg, dtype=torch.float32, device="cuda"):
    """Build the refactored TRT-LLM ``Gemma4VisionModel`` with the TRTLLM attn backend.

    ``get_sub_model_config`` in ``modeling_gemma4mm.py`` always picks
    ``attn_backend="TRTLLM"`` for the vision tower, so unit tests mirror that.
    """
    mc = ModelConfig(
        pretrained_config=vision_cfg,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        attn_backend="TRTLLM",
    )
    tower = Gemma4VisionModel(mc).to(device).to(dtype).eval()
    # The engine builds the encoder AttentionMetadata after model load via
    # `setup_mm_encoder_attn_metadata`; standalone tests must mirror
    # that before the encoder forward.
    tower.setup_attn_metadata(max_num_tokens=_ENCODER_TEST_MAX_NUM_TOKENS)
    return tower


# ---------------------------------------------------------------------------
# Tier 0/1 — refactored vision tower
# ---------------------------------------------------------------------------


class TestGemma4VisionTower(unittest.TestCase):
    """Refactored ``Gemma4VisionModel`` (Option B) — Attention base class path.

    Covers:
      - build via ``ModelConfig`` with TRTLLM backend
      - random-weight forward (shape + NaN check)
      - HF state_dict → ``load_weights`` weight fusion (q/k/v → qkv_proj)
      - HF ↔ TRT forward parity (no clamp)
    """

    def test_build_from_model_config(self):
        """``Gemma4VisionModel(ModelConfig)`` exposes the expected submodules."""
        vision_cfg = Gemma4VisionConfig(**SMALL_VISION_CONFIG)
        tower = _build_trt_vision_tower(vision_cfg, dtype=torch.bfloat16)

        self.assertIsNotNone(tower.patch_embedder)
        self.assertIsNotNone(tower.encoder)
        self.assertIsNotNone(tower.pooler)
        self.assertEqual(len(tower.encoder.layers), vision_cfg.num_hidden_layers)
        # Standardize buffers must register when standardize=True (HF parity).
        self.assertTrue(hasattr(tower, "std_bias"))
        self.assertTrue(hasattr(tower, "std_scale"))

    @torch.no_grad()
    def test_forward_random_weights(self):
        """Forward smoke test with HF-default-init weights.

        Production loads weights via ``load_weights(hf_state_dict)``, so
        seeding through an HF tower's ``state_dict`` is the right sanity
        check. PyTorch-default init on TRT-LLM ``Linear`` / fused ``qkv_proj``
        can saturate the TRTLLM attention kernel at this small head_dim and
        produce NaN — that is a kernel-input contract, not a model bug, and
        is already covered indirectly by the parity tests below.
        """
        torch.manual_seed(0)
        vision_cfg = Gemma4VisionConfig(**SMALL_VISION_CONFIG)
        hf_tower = HFGemma4VisionModel(vision_cfg).to("cuda").to(torch.float32).eval()
        tower = _build_trt_vision_tower(vision_cfg, dtype=torch.float32)
        tower.load_weights(dict(hf_tower.state_dict()))

        pv, pos, output_length = _make_dummy_pixel_input(vision_cfg, dtype=torch.float32)
        with torch.inference_mode():
            out = tower(pv, pos, output_length=output_length).last_hidden_state

        self.assertEqual(out.shape, torch.Size([output_length, vision_cfg.hidden_size]))
        self.assertFalse(out.isnan().any(), "Vision tower output contains NaN")

    @torch.no_grad()
    def test_forward_under_breakable_cuda_graph_uses_tower_metadata(self):
        """An inline encoder under the breakable graph flag keeps its own metadata.

        The outer forward installs the decoder's metadata for registered
        attention layers; vision attention must not pick it up.
        """
        torch.manual_seed(0)
        vision_cfg = Gemma4VisionConfig(**SMALL_VISION_CONFIG)
        hf_tower = HFGemma4VisionModel(vision_cfg).to("cuda").to(torch.float32).eval()
        tower = _build_trt_vision_tower(vision_cfg, dtype=torch.float32)
        tower.load_weights(dict(hf_tower.state_dict()))
        # Stand-in for the decoder's metadata: same backend, different length.
        decoder_metadata = _build_trt_vision_tower(vision_cfg)._prepare_attn_metadata(
            torch.tensor([4], dtype=torch.int)
        )
        attrs = {
            **tower.model_config.extra_attrs,
            "attention_metadata": weakref.ref(decoder_metadata),
        }

        pv, pos, output_length = _make_dummy_pixel_input(vision_cfg, dtype=torch.float32)
        with torch.inference_mode():
            expected = tower(pv, pos, output_length=output_length).last_hidden_state
            with model_extra_attrs(attrs), enable_breakable_cuda_graph():
                actual = tower(pv, pos, output_length=output_length).last_hidden_state

        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)

    @torch.no_grad()
    def test_load_weights_fuses_qkv(self):
        """HF ``q_proj / k_proj / v_proj`` collapse into the fused ``qkv_proj``.

        Validates the ``_load_weights_impl`` ``params_map`` regex
        (``self_attn.q_proj.linear.weight`` → ``self_attn.q_proj.weight``) plus
        the built-in qkv fusion (``qkv_proj`` ← stack(q,k,v)).

        When ``head_dim`` is padded to an FMHA-supported size (e.g. 32 → 64,
        72 → 80), the fused ``qkv_proj.weight`` has zero-padded tail channels
        per head; comparison must apply the same zero-pad to the HF reference.
        """
        torch.manual_seed(0)
        vision_cfg = Gemma4VisionConfig(**SMALL_VISION_CONFIG)
        hf_tower = HFGemma4VisionModel(vision_cfg).to("cuda").to(torch.float32).eval()
        trt_tower = _build_trt_vision_tower(vision_cfg)

        trt_tower.load_weights(dict(hf_tower.state_dict()))

        # Spot-check: fused qkv_proj.weight == vstack(zero-pad(q,k,v)) from HF.
        hf_sd = hf_tower.state_dict()
        for i in range(vision_cfg.num_hidden_layers):
            attn = trt_tower.encoder.layers[i].self_attn
            nh = attn.num_heads
            nkv = attn.num_key_value_heads
            hf_hd = attn.hf_head_dim
            padded_hd = attn.head_dim

            def _pad_head_dim(t: torch.Tensor, heads: int) -> torch.Tensor:
                # t: (heads * hf_hd, hidden) → (heads * padded_hd, hidden)
                if padded_hd == hf_hd:
                    return t
                t = t.view(heads, hf_hd, -1)
                zeros = t.new_zeros(heads, padded_hd - hf_hd, t.shape[-1])
                return torch.cat([t, zeros], dim=1).reshape(heads * padded_hd, -1)

            q = _pad_head_dim(hf_sd[f"encoder.layers.{i}.self_attn.q_proj.linear.weight"], nh)
            k = _pad_head_dim(hf_sd[f"encoder.layers.{i}.self_attn.k_proj.linear.weight"], nkv)
            v = _pad_head_dim(hf_sd[f"encoder.layers.{i}.self_attn.v_proj.linear.weight"], nkv)
            expected = torch.cat([q, k, v], dim=0)
            got = trt_tower.encoder.layers[i].self_attn.qkv_proj.weight.data
            torch.testing.assert_close(got.float(), expected.float(), atol=0, rtol=0)

    @torch.no_grad()
    def test_forward_parity_no_clamp(self):
        """HF ↔ TRT forward parity with ``use_clipped_linears=False``.

        Same shape/tolerance contract as ``gemma4_vision_smoke.py``
        Tier 1 (atol/rtol=5e-2) — the smoke at real dims hit
        diff.mean≈0.009; small dims should stay well inside.
        """
        torch.manual_seed(0)
        cfg_dict = deepcopy(SMALL_VISION_CONFIG)
        cfg_dict["use_clipped_linears"] = False
        vision_cfg = Gemma4VisionConfig(**cfg_dict)

        hf_tower = HFGemma4VisionModel(vision_cfg).to("cuda").to(torch.float32).eval()
        trt_tower = _build_trt_vision_tower(vision_cfg)
        trt_tower.load_weights(dict(hf_tower.state_dict()))

        pv, pos, output_length = _make_dummy_pixel_input(vision_cfg)
        with torch.inference_mode():
            hf_out = hf_tower(pv, pos, output_length=output_length).last_hidden_state
            trt_out = trt_tower(pv, pos, output_length=output_length).last_hidden_state

        hf_flat = hf_out.reshape(-1, vision_cfg.hidden_size)
        self.assertEqual(hf_flat.shape, trt_out.shape)
        diff = (hf_flat - trt_out).abs()
        atol, rtol = 5e-2, 5e-2
        self.assertTrue(
            torch.allclose(hf_flat, trt_out, atol=atol, rtol=rtol),
            f"max diff={diff.max().item():.4f} mean diff={diff.mean().item():.4f}",
        )

    @torch.no_grad()
    def test_forward_batched_matches_per_image_loop(self):
        """B>1 single-call equivalence to per-image looped calls.

        The caller ``_get_image_features`` was rewritten to feed all images
        in one batched ``vision_tower`` call (varlen ``cu_seqlens`` attention).
        This regression test guards that the batched path is numerically
        equivalent to looping ``B=1`` calls and concatenating. If a future
        change introduces cross-image leakage (e.g. shared attn_metadata
        state not properly reset, or pooler bleeding across images), the
        loop-vs-batched diff catches it.
        """
        torch.manual_seed(0)
        cfg_dict = deepcopy(SMALL_VISION_CONFIG)
        cfg_dict["use_clipped_linears"] = False
        vision_cfg = Gemma4VisionConfig(**cfg_dict)

        hf_tower = HFGemma4VisionModel(vision_cfg).to("cuda").to(torch.float32).eval()
        trt_tower = _build_trt_vision_tower(vision_cfg)
        trt_tower.load_weights(dict(hf_tower.state_dict()))

        B = 3
        pv_batched, pos_batched, output_length = _make_dummy_pixel_input(vision_cfg, B=B)

        # Path 1 (legacy): per-image loop, B=1 each, then concat.
        per_image = []
        with torch.inference_mode():
            for i in range(B):
                out_i = trt_tower(
                    pv_batched[i : i + 1],
                    pos_batched[i : i + 1],
                    output_length=output_length,
                ).last_hidden_state
                per_image.append(out_i)
        looped = torch.cat(per_image, dim=0)

        # Path 2 (new): single batched call.
        with torch.inference_mode():
            batched = trt_tower(
                pv_batched, pos_batched, output_length=output_length
            ).last_hidden_state

        # Shape must match (both flat, N_valid_total = B * output_length when
        # all images have full validity, as in this dummy input).
        self.assertEqual(looped.shape, batched.shape)
        # Values should be byte-equivalent (deterministic FULL attention on
        # both paths, no cross-image bleed). Allow a small atol for tiny
        # kernel-order tile reshuffles, but no rtol slack.
        diff = (looped - batched).abs()
        self.assertTrue(
            torch.allclose(looped, batched, atol=1e-4, rtol=0),
            f"Cross-image batched call diverges from per-image loop: "
            f"max diff={diff.max().item():.6f} mean diff={diff.mean().item():.6f}",
        )

    @torch.no_grad()
    def test_forward_image_seq_lens_kwarg_matches_default(self):
        """``image_seq_lens`` kwarg path is byte-equivalent to the default.

        The tower derives per-image seq_lens entirely on CPU — no GPU
        reduction, no D2H sync. Two CPU branches:
          - ``image_seq_lens`` is provided (production: ``Gemma4InputProcessor``
            emits it alongside ``image_position_ids``)
          - ``image_seq_lens is None`` and the dummy/test input has no ``-1``
            padding → fall back to ``[N] * B`` (every patch valid)

        For a full-grid synthetic input the two branches must produce
        identical output, since the explicit list ``[N] * B`` is exactly
        what the default fallback computes.
        """
        torch.manual_seed(0)
        cfg_dict = deepcopy(SMALL_VISION_CONFIG)
        cfg_dict["use_clipped_linears"] = False
        vision_cfg = Gemma4VisionConfig(**cfg_dict)

        hf_tower = HFGemma4VisionModel(vision_cfg).to("cuda").to(torch.float32).eval()
        trt_tower = _build_trt_vision_tower(vision_cfg)
        trt_tower.load_weights(dict(hf_tower.state_dict()))

        B = 3
        pv, pos, output_length = _make_dummy_pixel_input(vision_cfg, B=B)
        full_seq_lens = [pos.shape[1]] * B

        with torch.inference_mode():
            default_path = trt_tower(pv, pos, output_length=output_length).last_hidden_state
            explicit_path = trt_tower(
                pv, pos, output_length=output_length, image_seq_lens=full_seq_lens
            ).last_hidden_state

        self.assertEqual(default_path.shape, explicit_path.shape)
        diff = (default_path - explicit_path).abs()
        self.assertTrue(
            torch.allclose(default_path, explicit_path, atol=1e-4, rtol=0),
            f"image_seq_lens kwarg path diverges from default-all-valid path: "
            f"max diff={diff.max().item():.6f}",
        )


class TestGemma4VisionTowerClamp(unittest.TestCase):
    """``use_clipped_linears=True`` — exercises the clamp-buffer remap path.

    HF lays out clamps as:
      ``encoder.layers.{i}.self_attn.{q,k,v}_proj.{input,output}_{min,max}``
      ``encoder.layers.{i}.self_attn.o_proj.{input,output}_{min,max}``
    TRT-LLM collapses to:
      ``encoder.layers.{i}.self_attn.qkv_input_{min,max}`` (shared, q/k/v must agree)
      ``encoder.layers.{i}.self_attn.{q,k,v}_output_{min,max}``
      ``encoder.layers.{i}.self_attn.o_{input,output}_{min,max}``
    """

    @torch.no_grad()
    def test_clamp_buffers_remap_and_parity(self):
        torch.manual_seed(0)
        cfg_dict = deepcopy(SMALL_VISION_CONFIG)
        cfg_dict["use_clipped_linears"] = True
        vision_cfg = Gemma4VisionConfig(**cfg_dict)

        hf_tower = HFGemma4VisionModel(vision_cfg).to("cuda").to(torch.float32).eval()
        trt_tower = _build_trt_vision_tower(vision_cfg)

        # Inject finite, non-default clamps into HF state_dict so the remap
        # path has something concrete to copy (default is ±inf — a no-op).
        # Same value on q/k/v so the fusion assertion in
        # ``_remap_clamp_buffers`` is satisfied.
        hf_sd = dict(hf_tower.state_dict())
        QKV_LO, QKV_HI = -1.5, 1.5
        Q_OUT_LO, Q_OUT_HI = -2.0, 2.0
        K_OUT_LO, K_OUT_HI = -2.5, 2.5
        V_OUT_LO, V_OUT_HI = -3.0, 3.0
        O_IN_LO, O_IN_HI = -4.0, 4.0
        O_OUT_LO, O_OUT_HI = -5.0, 5.0
        for i in range(vision_cfg.num_hidden_layers):
            prefix = f"encoder.layers.{i}.self_attn"
            for sec in ("q", "k", "v"):
                hf_sd[f"{prefix}.{sec}_proj.input_min"] = torch.tensor(QKV_LO)
                hf_sd[f"{prefix}.{sec}_proj.input_max"] = torch.tensor(QKV_HI)
            hf_sd[f"{prefix}.q_proj.output_min"] = torch.tensor(Q_OUT_LO)
            hf_sd[f"{prefix}.q_proj.output_max"] = torch.tensor(Q_OUT_HI)
            hf_sd[f"{prefix}.k_proj.output_min"] = torch.tensor(K_OUT_LO)
            hf_sd[f"{prefix}.k_proj.output_max"] = torch.tensor(K_OUT_HI)
            hf_sd[f"{prefix}.v_proj.output_min"] = torch.tensor(V_OUT_LO)
            hf_sd[f"{prefix}.v_proj.output_max"] = torch.tensor(V_OUT_HI)
            hf_sd[f"{prefix}.o_proj.input_min"] = torch.tensor(O_IN_LO)
            hf_sd[f"{prefix}.o_proj.input_max"] = torch.tensor(O_IN_HI)
            hf_sd[f"{prefix}.o_proj.output_min"] = torch.tensor(O_OUT_LO)
            hf_sd[f"{prefix}.o_proj.output_max"] = torch.tensor(O_OUT_HI)

        # Mirror the injected values into HF buffers so HF and TRT both clamp.
        hf_tower.load_state_dict(hf_sd, strict=False)

        trt_tower.load_weights(hf_sd)

        # Buffers must now be live (non-inf) on TRT side.
        for i in range(vision_cfg.num_hidden_layers):
            attn = trt_tower.encoder.layers[i].self_attn
            self.assertAlmostEqual(attn.qkv_input_min.item(), QKV_LO, places=5)
            self.assertAlmostEqual(attn.qkv_input_max.item(), QKV_HI, places=5)
            self.assertAlmostEqual(attn.q_output_min.item(), Q_OUT_LO, places=5)
            self.assertAlmostEqual(attn.q_output_max.item(), Q_OUT_HI, places=5)
            self.assertAlmostEqual(attn.k_output_min.item(), K_OUT_LO, places=5)
            self.assertAlmostEqual(attn.k_output_max.item(), K_OUT_HI, places=5)
            self.assertAlmostEqual(attn.v_output_min.item(), V_OUT_LO, places=5)
            self.assertAlmostEqual(attn.v_output_max.item(), V_OUT_HI, places=5)
            self.assertAlmostEqual(attn.o_input_min.item(), O_IN_LO, places=5)
            self.assertAlmostEqual(attn.o_input_max.item(), O_IN_HI, places=5)
            self.assertAlmostEqual(attn.o_output_min.item(), O_OUT_LO, places=5)
            self.assertAlmostEqual(attn.o_output_max.item(), O_OUT_HI, places=5)

        pv, pos, output_length = _make_dummy_pixel_input(vision_cfg)
        with torch.inference_mode():
            hf_out = hf_tower(pv, pos, output_length=output_length).last_hidden_state
            trt_out = trt_tower(pv, pos, output_length=output_length).last_hidden_state

        hf_flat = hf_out.reshape(-1, vision_cfg.hidden_size)
        self.assertEqual(hf_flat.shape, trt_out.shape)
        diff = (hf_flat - trt_out).abs()
        atol, rtol = 5e-2, 5e-2
        self.assertTrue(
            torch.allclose(hf_flat, trt_out, atol=atol, rtol=rtol),
            f"clamped parity max diff={diff.max().item():.4f} mean diff={diff.mean().item():.4f}",
        )

    def test_clamp_qkv_input_mismatch_raises(self):
        """q/k/v input clamps must agree — collapse must not silently lose info."""
        cfg_dict = deepcopy(SMALL_VISION_CONFIG)
        cfg_dict["use_clipped_linears"] = True
        vision_cfg = Gemma4VisionConfig(**cfg_dict)

        hf_tower = HFGemma4VisionModel(vision_cfg).to("cuda").to(torch.float32).eval()
        trt_tower = _build_trt_vision_tower(vision_cfg)

        hf_sd = dict(hf_tower.state_dict())
        # Set q/k/v input_min to *different* values for layer 0 — load must fail.
        hf_sd["encoder.layers.0.self_attn.q_proj.input_min"] = torch.tensor(-1.0)
        hf_sd["encoder.layers.0.self_attn.k_proj.input_min"] = torch.tensor(-1.1)
        hf_sd["encoder.layers.0.self_attn.v_proj.input_min"] = torch.tensor(-1.0)
        hf_sd["encoder.layers.0.self_attn.q_proj.input_max"] = torch.tensor(1.0)
        hf_sd["encoder.layers.0.self_attn.k_proj.input_max"] = torch.tensor(1.0)
        hf_sd["encoder.layers.0.self_attn.v_proj.input_max"] = torch.tensor(1.0)

        with self.assertRaises(ValueError):
            trt_tower.load_weights(hf_sd)


# ---------------------------------------------------------------------------
# Multimodal embedder (unchanged from skeleton — already covers the
# refactored ``Gemma4MultimodalEmbedder``).
# ---------------------------------------------------------------------------


class TestGemma4MultimodalEmbedder(unittest.TestCase):
    """Test the multimodal embedder projection layer."""

    def test_embedder_instantiation(self):
        """Embedder creates norm + projection with correct dimensions."""
        embedder = Gemma4MultimodalEmbedder(
            mm_hidden_size=64,
            text_hidden_size=128,
            eps=1e-6,
            dtype=torch.bfloat16,
        )
        self.assertEqual(embedder.embedding_projection.weight.shape, torch.Size([128, 64]))

    @torch.no_grad()
    def test_embedder_forward(self):
        """Embedder forward: norm → linear, output matches expected shape."""
        embedder = (
            Gemma4MultimodalEmbedder(
                mm_hidden_size=64,
                text_hidden_size=128,
                dtype=torch.bfloat16,
            )
            .to("cuda")
            .to(torch.bfloat16)
        )
        torch.nn.init.xavier_uniform_(embedder.embedding_projection.weight.data)

        x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            out = embedder(x)
        self.assertEqual(out.shape, torch.Size([4, 128]))
        self.assertFalse(out.isnan().any())

    @torch.no_grad()
    def test_embedder_matches_hf(self):
        """Compare embedder output with HF Gemma4MultimodalEmbedder."""
        vision_cfg = Gemma4VisionConfig(**SMALL_VISION_CONFIG)
        text_cfg = Gemma4TextConfig(**SMALL_TEXT_CONFIG)
        dtype = torch.bfloat16
        device = "cuda"

        hf_embedder = HFGemma4MultimodalEmbedder(vision_cfg, text_cfg).to(dtype).to(device).eval()

        trt_embedder = Gemma4MultimodalEmbedder(
            mm_hidden_size=vision_cfg.hidden_size,
            text_hidden_size=text_cfg.hidden_size,
            eps=vision_cfg.rms_norm_eps,
            dtype=dtype,
        ).to(device)

        trt_embedder.embedding_projection.weight.data.copy_(
            hf_embedder.embedding_projection.weight.data
        )

        x = torch.randn(4, vision_cfg.hidden_size, device=device, dtype=dtype)
        with torch.inference_mode():
            hf_out = hf_embedder(x)
            trt_out = trt_embedder(x)

        self.assertTrue(
            torch.allclose(hf_out, trt_out, atol=1e-2),
            f"Embedder max diff: {(hf_out - trt_out).abs().max()}",
        )


# ---------------------------------------------------------------------------
# Vision + embedder end-to-end (no LLM, no real model required)
# ---------------------------------------------------------------------------


class TestGemma4VisionPipeline(unittest.TestCase):
    """Full vision-pipeline parity: pixel_values → tower → embedder → text_hidden.

    Replaces the pre-refactor ``test_vision_pipeline_matches_hf`` which built
    the tower via ``AutoModel.from_config`` and the projection via
    ``load_state_dict``. Both sides now use the refactored TRT-LLM tower +
    embedder; weights flow through the production ``load_weights`` path.
    """

    @torch.no_grad()
    def test_pipeline_matches_hf(self):
        torch.manual_seed(0)
        vision_cfg = Gemma4VisionConfig(**SMALL_VISION_CONFIG)
        text_cfg = Gemma4TextConfig(**SMALL_TEXT_CONFIG)
        dtype = torch.float32
        device = "cuda"

        # --- HF pipeline ---
        hf_tower = HFGemma4VisionModel(vision_cfg).to(device).to(dtype).eval()
        hf_embedder = HFGemma4MultimodalEmbedder(vision_cfg, text_cfg).to(device).to(dtype).eval()

        # --- TRT-LLM pipeline ---
        trt_tower = _build_trt_vision_tower(vision_cfg, dtype=dtype, device=device)
        trt_tower.load_weights(dict(hf_tower.state_dict()))

        trt_embedder = Gemma4MultimodalEmbedder(
            mm_hidden_size=vision_cfg.hidden_size,
            text_hidden_size=text_cfg.hidden_size,
            eps=vision_cfg.rms_norm_eps,
            dtype=dtype,
        ).to(device)
        trt_embedder.embedding_projection.weight.data.copy_(
            hf_embedder.embedding_projection.weight.data
        )

        pv, pos, output_length = _make_dummy_pixel_input(
            vision_cfg, B=1, side=6, dtype=dtype, device=device
        )

        with torch.inference_mode():
            hf_hidden = hf_tower(pv, pos, output_length=output_length).last_hidden_state
            hf_out = hf_embedder(hf_hidden)
            trt_hidden = trt_tower(pv, pos, output_length=output_length).last_hidden_state
            # Production ``_get_image_features`` adds a batch dim around the
            # embedder call. Mirror that exactly so the projection's input
            # shape contract is what production sees.
            trt_out = trt_embedder(trt_hidden.unsqueeze(0)).squeeze(0)

        # HF returns (B, output_length, H); TRT returns (N_valid, H). For B=1
        # with no padding, N_valid == output_length, so the flattened shapes
        # must match.
        hf_flat = hf_out.reshape(-1, text_cfg.hidden_size)
        self.assertEqual(hf_flat.shape, trt_out.shape)
        diff = (hf_flat - trt_out).abs()
        self.assertTrue(
            torch.allclose(hf_flat, trt_out, atol=5e-2, rtol=5e-2),
            f"Pipeline max diff={diff.max().item():.4f} mean diff={diff.mean().item():.4f}",
        )


# ---------------------------------------------------------------------------
# Multimodal wrapper (LLM + vision tower + embedder)
# ---------------------------------------------------------------------------


class TestGemma4ForConditionalGeneration(unittest.TestCase):
    """Test the multimodal VLM wrapper."""

    @staticmethod
    def _make_model() -> Gemma4ForConditionalGeneration:
        text_config = Gemma4TextConfig(**SMALL_TEXT_CONFIG)
        vision_config = Gemma4VisionConfig(**SMALL_VISION_CONFIG)
        config = Gemma4Config(
            text_config=text_config,
            vision_config=vision_config,
            audio_config=None,
        )
        model_config = ModelConfig(
            pretrained_config=config,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            attn_backend="FLASHINFER",
        )
        return Gemma4ForConditionalGeneration(model_config)

    def test_instantiation_with_vision(self):
        """VLM wrapper creates LLM + vision tower + embedder.

        Asserts ``vision_tower`` is the refactored TRT-LLM ``Gemma4VisionModel``
        (Option B), *not* the HF ``AutoModel`` placeholder used pre-refactor.
        """
        text_cfg = Gemma4TextConfig(**SMALL_TEXT_CONFIG)
        vision_cfg = Gemma4VisionConfig(**SMALL_VISION_CONFIG)
        config = Gemma4Config(
            text_config=text_cfg,
            vision_config=vision_cfg,
            audio_config=None,
        )

        mc = ModelConfig(
            pretrained_config=config,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            attn_backend="TRTLLM",
        )
        model = Gemma4ForConditionalGeneration(mc)

        self.assertIs(model.model_config.extra_attrs, mc.extra_attrs)
        self.assertIs(model.llm.model.model_config.extra_attrs, mc.extra_attrs)
        self.assertIsNotNone(model.llm)
        self.assertIsNotNone(model.vision_tower)
        self.assertIsNotNone(model.embed_vision)
        self.assertIsNone(model.audio_tower)
        self.assertIsNone(model.embed_audio)
        # Regression guard for Option B: the vision tower must be the native
        # TRT-LLM class, not ``transformers.AutoModel`` output.
        self.assertIsInstance(model.vision_tower, Gemma4VisionModel)

    def test_text_submodel_preserves_explicit_attention_backend(self):
        """The text submodel honors explicit backend overrides."""
        text_config = Gemma4TextConfig(**SMALL_TEXT_CONFIG)
        vision_config = Gemma4VisionConfig(**SMALL_VISION_CONFIG)
        config = Gemma4Config(
            text_config=text_config,
            vision_config=vision_config,
            audio_config=None,
        )

        for backend in ("FLASHINFER", "TRTLLM"):
            model_config = ModelConfig(
                pretrained_config=config,
                mapping=Mapping(world_size=1, tp_size=1, rank=0),
                attn_backend=backend,
            )
            text_model_config = Gemma4ForConditionalGeneration.get_sub_model_config(
                model_config, "text_config"
            )
            vision_model_config = Gemma4ForConditionalGeneration.get_sub_model_config(
                model_config, "vision_config"
            )

            self.assertEqual(text_model_config.attn_backend, backend)
            self.assertEqual(vision_model_config.attn_backend, "TRTLLM")

    def test_generation_only_omits_multimodal_token_types(self):
        model = self._make_model()
        raw_input_ids = torch.tensor([1, model.image_token_ids[0]], dtype=torch.int32)

        forward_kwargs = model.get_language_model_extra_forward_kwargs(
            attn_metadata=mock.Mock(num_contexts=0),
            raw_input_ids=raw_input_ids,
            position_ids=None,
            mm_inputs=mock.Mock(input_ids=None),
        )

        self.assertIsNone(forward_kwargs["mm_token_type_ids"])
        self.assertIsNone(forward_kwargs["ple_input_ids"])

    def test_context_builds_multimodal_token_types_without_prepared_input_ids(self):
        model = self._make_model()
        self.assertIsNotNone(model.video_token_ids)
        raw_input_ids = torch.tensor(
            [1, model.image_token_ids[0], model.video_token_ids[0]],
            dtype=torch.int32,
            device=model.image_token_ids.device,
        )

        forward_kwargs = model.get_language_model_extra_forward_kwargs(
            attn_metadata=mock.Mock(num_contexts=1),
            raw_input_ids=raw_input_ids,
            position_ids=None,
            mm_inputs=mock.Mock(input_ids=None),
        )

        torch.testing.assert_close(
            forward_kwargs["mm_token_type_ids"],
            torch.tensor([0, 1, 2], dtype=torch.long, device=raw_input_ids.device),
        )

    def test_language_model_forward_kwargs_forwards_attention_metadata(self):
        model = self._make_model()
        attn_metadata = object()
        mm_inputs = mock.Mock()

        with mock.patch.object(
            model, "get_language_model_extra_forward_kwargs", return_value={}
        ) as extra_kwargs:
            forward_kwargs = model.get_language_model_forward_kwargs(
                attn_metadata=attn_metadata,
                input_ids=None,
                raw_input_ids=None,
                position_ids=None,
                inputs_embeds=None,
                mm_inputs=mm_inputs,
                return_context_logits=False,
            )

        self.assertIs(extra_kwargs.call_args.kwargs["attn_metadata"], attn_metadata)
        self.assertIs(forward_kwargs["attn_metadata"], attn_metadata)

    def test_encoder_cache_reuses_image_embedding_across_requests(self):
        """Persistent cache reuse applies to the shared dense/MoE Gemma4 wrapper."""
        self.assertTrue(issubclass(Gemma4ForConditionalGeneration, MultimodalModelMixin))
        self.assertTrue(Gemma4ForConditionalGeneration.supports_encoder_cache)

        model = _Gemma4EncoderCacheHarness()
        first = model._get_or_encode_multimodal_embeddings([_make_keyed_image_param()])
        second = model._get_or_encode_multimodal_embeddings([_make_keyed_image_param()])

        self.assertEqual(model.encoder_calls, 1)
        torch.testing.assert_close(second, first)
        self.assertEqual(len(model._multimodal_encoder_cache), 1)

    @pytest.mark.cpu_only
    def test_encoder_cache_partial_hit_slices_gemma4_image_input(self):
        """A partial hit encodes only the missing Gemma4 image."""
        model = _Gemma4EncoderCacheHarness()
        shared_hash = [1] * 8
        normalization = _make_vision_normalization()
        for hashes in ([shared_hash], [shared_hash, [2] * 8]):
            param = _make_keyed_image_param(item_hashes=hashes)
            image = param.multimodal_data["image"]
            image["vision_normalization"] = normalization
            image["pixel_values"] = torch.arange(len(hashes) * 3, dtype=torch.uint8).reshape(
                len(hashes), 1, 3
            )
            with mock.patch.object(
                type(model), "encode_multimodal_inputs", wraps=model.encode_multimodal_inputs
            ) as encode:
                embeddings = model._get_or_encode_multimodal_embeddings([param])
            encoded_image = encode.call_args.args[0][0].multimodal_data["image"]
            self.assertIs(encoded_image["vision_normalization"], normalization)
            torch.testing.assert_close(encoded_image["pixel_values"], image["pixel_values"][-1:])

        self.assertEqual(model.encoder_calls, 2)
        torch.testing.assert_close(embeddings[:2], torch.ones(2, model.embedding_dim))
        torch.testing.assert_close(embeddings[2:], torch.full((2, model.embedding_dim), 2.0))
        self.assertEqual(len(model._multimodal_encoder_cache), 2)

    @pytest.mark.cpu_only
    def test_build_multimodal_encoder_input_slices_gemma4_image_metadata(self):
        """Gemma4 image position metadata follows the selected images."""
        param = _make_keyed_image_param(item_hashes=[[0] * 8, [1] * 8, [2] * 8])
        source_image = param.multimodal_data["image"]
        source_image["pixel_values"] = torch.arange(9, dtype=torch.uint8).reshape(3, 1, 3)
        source_image["vision_normalization"] = _make_vision_normalization()

        residual = _Gemma4EncoderCacheHarness().build_multimodal_encoder_input(param, [2, 0])

        residual_image = residual.multimodal_data["image"]
        torch.testing.assert_close(
            residual_image["pixel_values"], source_image["pixel_values"][[2, 0]]
        )
        torch.testing.assert_close(
            residual_image["image_position_ids"], source_image["image_position_ids"][[2, 0]]
        )
        self.assertEqual(residual_image["image_seq_lens"], [1, 1])
        self.assertIs(residual_image["vision_normalization"], source_image["vision_normalization"])

    def test_build_multimodal_encoder_input_slices_gemma4_audio_input(self):
        """Gemma4 audio features and their mask remain item-aligned."""
        audio_features = torch.arange(24, dtype=torch.float32).reshape(3, 4, 2)
        audio_mask = torch.arange(12).reshape(3, 4)
        shared_stats = torch.arange(3)
        param = MultimodalParams(
            multimodal_data={
                "audio": {
                    "audio_features": audio_features,
                    "audio_features_mask": audio_mask,
                    "shared_stats": shared_stats,
                },
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                    [("audio", 0), ("audio", 1), ("audio", 2)], output_embedding_lengths=[1, 1, 1]
                ),
            }
        )

        residual = _Gemma4EncoderCacheHarness().build_multimodal_encoder_input(param, [2, 0])

        residual_audio = residual.multimodal_data["audio"]
        torch.testing.assert_close(residual_audio["audio_features"], audio_features[[2, 0]])
        torch.testing.assert_close(residual_audio["audio_features_mask"], audio_mask[[2, 0]])
        assert residual_audio["shared_stats"] is shared_stats

    @pytest.mark.cpu_only
    def test_build_multimodal_encoder_input_slices_whole_videos(self):
        """A video item is the run of flattened frames its `num_frames` entry declares."""
        param = MultimodalParams(
            multimodal_data={
                "video": {
                    "pixel_values": torch.arange(18, dtype=torch.uint8).reshape(6, 1, 3),
                    "image_position_ids": torch.arange(6).reshape(6, 1, 1).expand(6, 1, 2),
                    "image_seq_lens": [10, 11, 12, 13, 14, 15],
                    "num_frames": [2, 1, 3],
                    "vision_normalization": _make_vision_normalization(),
                },
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                    [("video", 0), ("video", 1), ("video", 2)],
                    output_embedding_lengths=[1, 1, 1],
                ),
            }
        )

        residual = _Gemma4EncoderCacheHarness().build_multimodal_encoder_input(
            param, [2, 0], modality="video"
        )

        video = residual.multimodal_data["video"]
        torch.testing.assert_close(
            video["pixel_values"], param.multimodal_data["video"]["pixel_values"][[3, 4, 5, 0, 1]]
        )
        self.assertEqual(video["image_position_ids"][:, 0, 0].tolist(), [3, 4, 5, 0, 1])
        self.assertEqual(video["image_seq_lens"], [13, 14, 15, 10, 11])
        self.assertEqual(video["num_frames"], [3, 2])
        self.assertIs(
            video["vision_normalization"], param.multimodal_data["video"]["vision_normalization"]
        )

    def test_item_scheduling_encodes_selected_items_in_scheduler_order(self):
        """Selected items are sliced, encoded once per modality run, and split back per item."""

        processor = _make_item_input_processor()
        # 18 valid patches pool into 2 soft tokens per image or frame.
        images = _with_item_metadata(
            {
                "image": {
                    "pixel_values": torch.arange(3.0).reshape(3, 1, 1).expand(3, 18, 1),
                    "image_seq_lens": [18] * 3,
                }
            },
            processor,
        )
        videos = _with_item_metadata(
            {
                "video": {
                    "pixel_values": torch.arange(10.0, 15.0).reshape(5, 1, 1).expand(5, 18, 1),
                    "image_seq_lens": [18] * 5,
                    "num_frames": [2, 3],
                }
            },
            processor,
        )
        model = _Gemma4FrameEncoder()

        outputs = model.forward_multimodal_encoder_items(
            model.prepare_multimodal_encoder_inputs([(images, 2), (images, 0), (videos, 1)])
        )

        self.assertEqual(
            [output.flatten().tolist() for output in outputs],
            [[2.0] * 2, [0.0] * 2, [12.0] * 2 + [13.0] * 2 + [14.0] * 2],
        )
        self.assertEqual(len(model.frames_per_call), 2)

    @torch.no_grad()
    def test_item_encoding_matches_full_request_encoding(self):
        """Encoding selected items reproduces their rows of a whole-request encode."""
        torch.manual_seed(0)
        model = self._make_model()
        vision_cfg = model._top_config.vision_config
        model.vision_tower.load_weights(dict(HFGemma4VisionModel(vision_cfg).state_dict()))
        torch.nn.init.normal_(model.embed_vision.embedding_projection.weight, std=0.02)
        model.vision_tower.setup_attn_metadata(max_num_tokens=_ENCODER_TEST_MAX_NUM_TOKENS)
        processor = _make_item_input_processor()

        pixel_values, position_ids, _ = _make_dummy_pixel_input(
            vision_cfg, B=5, side=6, dtype=torch.bfloat16
        )
        # Image or frame 1 keeps only the top half of its patches.
        position_ids = position_ids.clone()
        position_ids[1, 18:] = -1
        seq_lens = (position_ids != -1).all(dim=-1).sum(dim=-1).tolist()
        for modality, extra_fields in (("image", {}), ("video", {"num_frames": [2, 3]})):
            with self.subTest(modality=modality):
                param = _with_item_metadata(
                    {
                        modality: {
                            "pixel_values": pixel_values,
                            "image_position_ids": position_ids,
                            "image_seq_lens": seq_lens,
                            **extra_fields,
                        }
                    },
                    processor,
                )
                lengths = param.get_item_layout()[1]
                expected = torch.split(model.encode_multimodal_inputs([param]), lengths)
                selected = [len(lengths) - 1, 0]

                outputs = model.forward_multimodal_encoder_items(
                    model.prepare_multimodal_encoder_inputs(
                        [(param, item_idx) for item_idx in selected]
                    )
                )

                for item_idx, output in zip(selected, outputs, strict=True):
                    torch.testing.assert_close(output, expected[item_idx], atol=1e-2, rtol=1e-2)

    def test_encoder_cache_partial_hit_slices_gemma4_audio_input(self):
        """A partial hit encodes only the missing Gemma4 audio item."""
        model = _Gemma4EncoderCacheHarness()
        shared_hash = [1] * 8
        model._get_or_encode_multimodal_embeddings([_make_keyed_audio_param([shared_hash])])

        embeddings = model._get_or_encode_multimodal_embeddings(
            [_make_keyed_audio_param([shared_hash, [2] * 8])]
        )

        self.assertEqual(model.encoder_calls, 2)
        torch.testing.assert_close(embeddings[:2], torch.ones(2, model.embedding_dim))
        torch.testing.assert_close(embeddings[2:], torch.full((2, model.embedding_dim), 2.0))
        self.assertEqual(len(model._multimodal_encoder_cache), 2)

    @pytest.mark.cpu_only
    def test_build_multimodal_encoder_input_uses_typed_audio_item_count(self):
        features = torch.arange(24).reshape(3, 4, 2)
        param = MultimodalParams(
            multimodal_data={
                "audio": {"audio_features": features},
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                    [("audio", 0), ("audio", 1), ("audio", 2)], [8, 8, 8], [1, 1, 1]
                ),
            }
        )

        residual = _Gemma4EncoderCacheHarness().build_multimodal_encoder_input(param, [2, 0])

        torch.testing.assert_close(
            residual.multimodal_data["audio"]["audio_features"], features[[2, 0]]
        )

    def test_encoder_cache_partial_hit_with_unsupported_item_axis_becomes_full_miss(self):
        """Unexpected Gemma4 image and audio layouts bypass partial cache reuse."""
        model = _Gemma4EncoderCacheHarness()
        shared_hash = [1] * 8
        cases = (
            ("image", "pixel_values", _make_keyed_image_param),
            ("audio", "audio_features", _make_keyed_audio_param),
        )

        for modality, input_key, make_param in cases:
            with self.subTest(modality=modality):
                model._get_or_encode_multimodal_embeddings([make_param([shared_hash])])
                param = make_param([shared_hash, [2] * 8])
                input_tensor = param.multimodal_data[modality][input_key]
                param.multimodal_data[modality][input_key] = torch.cat(
                    (input_tensor, input_tensor[:1]), dim=0
                )

                with unittest.mock.patch(
                    "tensorrt_llm._torch.models.modeling_gemma4mm.logger.warning_once"
                ) as warning_once:
                    partition = model.partition_encoder_cache(
                        param, model._multimodal_encoder_cache
                    )

                self.assertTrue(partition.is_full_miss)
                self.assertEqual(partition.hits, {})
                self.assertEqual(partition.miss_indices, [0, 1])
                warning_once.assert_called_once()

    @pytest.mark.cpu_only
    def test_encoder_cache_reuses_full_video_hits_and_reencodes_partial_hits(self):
        """Reuse complete video hits and encode the entire request on partial hits."""
        model = _Gemma4FrameEncoder()
        processor = _make_item_input_processor()
        for videos, expected in (
            ([[1], [2, 3]], [1, 1, 2, 2, 3, 3]),  # cold
            ([[1], [4, 5]], [1, 1, 4, 4, 5, 5]),  # first video cached
            ([[1], [4, 5]], [1, 1, 4, 4, 5, 5]),  # both cached
        ):
            param = _make_keyed_video_param(videos, processor)
            embeddings = model._get_or_encode_multimodal_embeddings([param])
            self.assertEqual(embeddings.flatten().tolist(), expected)
        self.assertEqual(model.frames_per_call, [3, 3])

    def test_chunked_prefill_reuses_cached_vision_embeddings(self):
        """Later active chunks slice cached features without rerunning vision."""
        model = self._make_model()
        embed_mask_cumsum = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        multimodal_param = MultimodalParams(
            multimodal_data=_single_item_data(
                "image", {"pixel_values": torch.zeros(1, 1, 1, device="cuda")}, 4
            ),
            multimodal_runtime=MultimodalRuntimeData(
                past_seen_token_num=0,
                chunk_end_pos=2,
                embed_mask_cumsum=embed_mask_cumsum,
            ),
        )
        expected_embeddings = torch.randn(4, SMALL_TEXT_CONFIG["hidden_size"], device="cuda")

        with unittest.mock.patch.object(
            model, "_get_image_features", return_value=expected_embeddings
        ) as image_encoder:
            all_embeddings = get_multimodal_embeddings(
                model.encode_multimodal_inputs, [multimodal_param]
            )
            first_chunk = find_input_mm_embeds(all_embeddings, [multimodal_param])

            multimodal_param.multimodal_runtime = MultimodalRuntimeData(
                past_seen_token_num=2,
                chunk_end_pos=4,
                embed_mask_cumsum=embed_mask_cumsum,
            )
            all_embeddings = get_multimodal_embeddings(
                model.encode_multimodal_inputs, [multimodal_param]
            )
            second_chunk = find_input_mm_embeds(all_embeddings, [multimodal_param])

        image_encoder.assert_called_once()
        torch.testing.assert_close(first_chunk[0], expected_embeddings[:2])
        torch.testing.assert_close(second_chunk[0], expected_embeddings[2:])

    def test_chunk_without_multimodal_tokens_is_inactive(self):
        """A text-only chunk does not schedule the multimodal encoder."""
        multimodal_param = MultimodalParams(
            multimodal_data={"image": {"pixel_values": torch.zeros(1, 1, 1)}},
            multimodal_runtime=MultimodalRuntimeData(
                past_seen_token_num=0,
                chunk_end_pos=2,
                embed_mask_cumsum=torch.tensor([0, 0, 1, 2], dtype=torch.int64),
            ),
        )
        self.assertEqual(
            Gemma4ForConditionalGeneration.select_multimodal_params(None, [multimodal_param], 1),
            [],
        )

    def test_mixed_modality_batch_preserves_request_order(self):
        """Cached mixed-modality embeddings retain their request order."""
        model = self._make_model()
        params = [
            MultimodalParams(
                multimodal_data=_single_item_data(
                    modality, {"pixel_values": torch.tensor([[[value]]])}, 1
                ),
                multimodal_runtime=MultimodalRuntimeData(
                    past_seen_token_num=0,
                    chunk_end_pos=1,
                    embed_mask_cumsum=torch.tensor([1], dtype=torch.int64),
                ),
            )
            for modality, value in (("video", 2.0), ("image", 1.0), ("video", 3.0))
        ]

        with unittest.mock.patch.object(
            model,
            "_get_image_features",
            side_effect=lambda pixel_values, **_: pixel_values[:, 0],
        ):
            embeddings = get_multimodal_embeddings(model.encode_multimodal_inputs, params)

        expected = torch.tensor([[2.0], [1.0], [3.0]])
        torch.testing.assert_close(embeddings[0], expected)
        for param, expected_embedding in zip(params, expected, strict=True):
            torch.testing.assert_close(
                param.multimodal_data["multimodal_embedding"], expected_embedding.unsqueeze(0)
            )

    def test_single_request_with_multiple_modalities_raises(self):
        """Mixed-modality requests are rejected until prompt-order handling is supported."""
        model = self._make_model()
        multimodal_param = MultimodalParams(
            multimodal_data={
                "image": {"pixel_values": torch.tensor([[[1.0]]])},
                "video": {"pixel_values": torch.tensor([[[2.0]]])},
            }
        )

        with self.assertRaisesRegex(
            ValueError,
            "requests containing multiple multimodal input types are not supported",
        ):
            model.encode_multimodal_inputs([multimodal_param])

    def test_instantiation_without_vision(self):
        """VLM wrapper works text-only when vision_config is None."""
        text_cfg = Gemma4TextConfig(**SMALL_TEXT_CONFIG)
        config = Gemma4Config(
            text_config=text_cfg,
            vision_config=None,
            audio_config=None,
        )

        mc = ModelConfig(
            pretrained_config=config,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            attn_backend="TRTLLM",
        )
        model = Gemma4ForConditionalGeneration(mc)

        self.assertIsNotNone(model.llm)
        self.assertIsNone(model.vision_tower)
        self.assertIsNone(model.embed_vision)


# ---------------------------------------------------------------------------
# Encoder items for item scheduling and memory profiling (processor configs only)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
class TestGemma4EncoderItems(unittest.TestCase):
    """Item metadata, encoder budgets, and profiling dummies of the Gemma4 input processor."""

    def test_image_items_cost_padded_patches_and_yield_valid_soft_tokens(self):
        processor = _make_item_input_processor()
        position_ids = torch.zeros(2, 2520, 2, dtype=torch.long)
        position_ids[1, 1260:] = -1  # The second image fills half of its patch slots.

        metadata = processor.get_mm_item_metadata(
            [],
            {
                "image": {
                    "pixel_values": torch.zeros(2, 2520, 1),
                    "image_position_ids": position_ids,
                }
            },
        )

        self.assertEqual(list(metadata.item_refs), [("image", 0), ("image", 1)])
        self.assertEqual(list(metadata.encoder_token_lengths), [2520, 2520])
        self.assertEqual(list(metadata.output_embedding_lengths), [280, 140])

    def test_image_order_preserves_bidirectional_windows(self) -> None:
        processor = _make_item_input_processor()
        order = [{"modality": "image", "index": i} for i in (1, 0)]
        image = {"pixel_values": torch.zeros(2, 18, 1), "image_seq_lens": [18, 9]}
        causal = processor.get_mm_item_metadata([7, 7, 0, 7], {"image": image}, order)
        self.assertEqual(causal.output_embedding_lengths, (1, 2))

        processor.mm_bidirectional_blocks = True
        with self.assertRaisesRegex(ValueError, "prompt item order"):
            processor.get_mm_item_metadata([7, 7, 0, 7], {"image": image}, order)

        image["image_seq_lens"] = [9, 9]
        metadata = processor.get_mm_item_metadata([7, 0, 7], {"image": image}, order)
        self.assertEqual(metadata.item_refs, (("image", 1), ("image", 0)))

    def test_video_items_span_their_frames(self):
        processor = _make_item_input_processor()
        data = {
            "video": {
                "pixel_values": torch.zeros(5, 630, 1),
                "image_seq_lens": [630, 630, 315, 315, 315],
                "num_frames": [2, 3],
            }
        }
        metadata = processor.get_mm_item_metadata([], data)

        self.assertEqual(list(metadata.item_refs), [("video", 0), ("video", 1)])
        self.assertEqual(list(metadata.encoder_token_lengths), [1260, 1890])
        self.assertEqual(list(metadata.output_embedding_lengths), [140, 105])
        self.assertEqual(metadata.input_partitions["video"]["image_seq_lens"].item_lengths, (2, 3))
        self.assertEqual(
            metadata.input_partitions["video"]["image_seq_lens"].select(
                data["video"]["image_seq_lens"], [1, 0]
            ),
            [315, 315, 315, 630, 630],
        )
        reordered = processor.get_mm_item_metadata(
            [], data, [{"modality": "video", "index": 1}, {"modality": "video", "index": 0}]
        )
        self.assertEqual(reordered.item_refs, (("video", 1), ("video", 0)))
        self.assertEqual(reordered.encoder_token_lengths, (1890, 1260))
        self.assertEqual(reordered.output_embedding_lengths, (105, 140))

    def test_video_order_preserves_bidirectional_windows(self) -> None:
        processor = _make_item_input_processor()
        processor.mm_bidirectional_blocks = True
        video = {
            "pixel_values": torch.zeros(3, 18, 1),
            "image_seq_lens": [9, 9, 18],
            "num_frames": [2, 1],
        }
        order = [{"modality": "video", "index": i} for i in (1, 0)]
        with self.assertRaisesRegex(ValueError, "prompt item order"):
            processor.get_mm_item_metadata([7, 0, 7, 0, 7, 7], {"video": video}, order)

        video["image_seq_lens"] = [9, 9, 9]
        metadata = processor.get_mm_item_metadata([7, 0, 7, 0, 7], {"video": video}, order)
        self.assertEqual(metadata.output_embedding_lengths, (1, 2))

    def test_audio_items_count_subsampled_frames(self):
        """Each clip yields ceil(valid mel frames / 4) rows, the count HF's processor inserts."""
        processor = _make_item_input_processor(audio_seq_length=750)
        mask = torch.zeros(2, 10, dtype=torch.bool)
        mask[0] = True
        mask[1, :5] = True

        metadata = processor.get_mm_item_metadata(
            [],
            {"audio": {"audio_features": torch.zeros(2, 10, 128), "audio_features_mask": mask}},
        )

        self.assertEqual(list(metadata.item_refs), [("audio", 0), ("audio", 1)])
        self.assertEqual(list(metadata.encoder_token_lengths), [3, 3])
        self.assertEqual(list(metadata.output_embedding_lengths), [3, 2])

    def test_mixed_modality_request_is_rejected(self):
        processor = _make_item_input_processor(audio_seq_length=750)
        with self.assertRaisesRegex(ValueError, "multiple multimodal input types"):
            processor.get_mm_item_metadata(
                [],
                {
                    "image": {"pixel_values": torch.zeros(1, 2520, 1)},
                    "audio": {"audio_features": torch.zeros(1, 10, 128)},
                },
            )

    def test_max_tokens_per_item(self):
        processor = _make_item_input_processor(image_soft_tokens=1120)
        self.assertEqual(processor.get_mm_max_tokens_per_item(), {"image": 10080, "video": 20160})
        # Under a budget, images that do not fit are left out and videos keep the frames that fit.
        self.assertEqual(
            processor.get_mm_max_tokens_per_item(max_num_encoder_tokens=8192), {"video": 13 * 630}
        )

        audio_processor = _make_item_input_processor(audio_seq_length=750)
        self.assertEqual(
            audio_processor.get_mm_max_tokens_per_item(),
            {"image": 2520, "video": 20160, "audio": 750},
        )

    def test_video_beyond_the_default_frame_count_fills_the_budget(self):
        """A budget above the default video admits longer videos, so the profiling dummy grows."""
        processor = _make_item_input_processor(num_frames=32)
        self.assertEqual(
            processor.get_mm_max_tokens_per_item(max_num_encoder_tokens=30000)["video"], 47 * 630
        )

        budget = 64 * 630
        self.assertEqual(
            processor.get_mm_max_tokens_per_item(max_num_encoder_tokens=budget)["video"], budget
        )
        dummy = processor.get_dummy_mm_data(max_num_encoder_tokens=budget, mm_counts={"video": 1})
        self.assertEqual(dummy["video"]["num_frames"], [64])
        metadata = processor.get_mm_item_metadata([], dummy)
        self.assertEqual(list(metadata.encoder_token_lengths), [budget])

    def test_encoder_iteration_bounds(self):
        processor = _make_item_input_processor()
        self.assertEqual(processor.get_max_mm_encoder_output_embeddings(20160), 2240)
        # Each image or video frame is one attention sequence of at least 630 padded patches.
        self.assertEqual(
            processor.get_mm_encoder_attention_metadata_capacity(20160), {"attention": 32}
        )

        audio_processor = _make_item_input_processor(audio_seq_length=750)
        self.assertEqual(audio_processor.get_max_mm_encoder_output_embeddings(20160), 20160)

    def test_dummy_items_have_the_largest_legal_size(self):
        processor = _make_item_input_processor(audio_seq_length=750)
        budget = 8192
        max_tokens_per_item = processor.get_mm_max_tokens_per_item(max_num_encoder_tokens=budget)
        self.assertEqual(set(max_tokens_per_item), {"image", "video", "audio"})

        for modality, item_tokens in max_tokens_per_item.items():
            with self.subTest(modality=modality):
                num_items = budget // item_tokens
                dummy = processor.get_dummy_mm_data(
                    max_num_encoder_tokens=budget, mm_counts={modality: num_items}
                )

                metadata = dummy[MULTIMODAL_ENCODER_ITEM_METADATA_KEY]

                self.assertEqual(list(metadata.encoder_token_lengths), [item_tokens] * num_items)
                # Every patch slot or mel frame holds valid input.
                rows_per_item = item_tokens if modality == "audio" else item_tokens // 9
                self.assertEqual(
                    list(metadata.output_embedding_lengths), [rows_per_item] * num_items
                )

    def test_dummy_rejects_items_beyond_the_budget(self):
        processor = _make_item_input_processor()
        with self.assertRaisesRegex(ValueError, "exceed"):
            processor.get_dummy_mm_data(max_num_encoder_tokens=5000, mm_counts={"image": 2})

    def test_dummy_vision_layout_matches_hf_processors(self):
        """A dummy image or frame has the patch layout HF gives a full-size image or frame."""
        from PIL import Image

        processor = _make_item_input_processor(image_soft_tokens=70)
        # 70 soft tokens lay out on a 7 x 10 grid: 21 x 30 patches of 16 px.
        hf_image = Gemma4ImageProcessor(max_soft_tokens=70)(
            images=[Image.new("RGB", (480, 336))], return_tensors="pt"
        )
        image = processor.get_dummy_mm_data(max_num_encoder_tokens=630, mm_counts={"image": 1})[
            "image"
        ]
        torch.testing.assert_close(image["image_position_ids"], hf_image["image_position_ids"])
        self.assertEqual(image["pixel_values"].shape, hf_image["pixel_values"].shape)

        hf_video = processor._video_processor(
            videos=[torch.zeros(2, 3, 336, 480, dtype=torch.uint8)],
            do_sample_frames=False,
            return_tensors="pt",
        )
        video = processor.get_dummy_mm_data(max_num_encoder_tokens=1260, mm_counts={"video": 1})[
            "video"
        ]
        torch.testing.assert_close(
            video["image_position_ids"], hf_video["video_position_ids"].flatten(0, 1)
        )
        self.assertEqual(video["num_frames"], [2])

    def test_only_the_encoder_model_opts_into_item_scheduling(self):
        """Gemma4 Unified projects merged patches without a tower, so it keeps both paths off."""
        self.assertTrue(Gemma4ForConditionalGeneration.supports_mm_encoder_item_scheduling)
        self.assertFalse(Gemma4UnifiedForConditionalGeneration.supports_mm_encoder_item_scheduling)

        unified = Gemma4UnifiedInputProcessor.__new__(Gemma4UnifiedInputProcessor)
        self.assertEqual(unified.get_mm_max_tokens_per_item(), {})
        with self.assertRaises(NotImplementedError):
            unified.get_mm_max_tokens_per_item(max_num_encoder_tokens=8192)
        self.assertIsNone(
            unified.get_mm_item_metadata([], {"image": {"pixel_values": torch.zeros(1)}})
        )
        data = {
            "video": {
                "pixel_values": torch.zeros(3, 8, 2),
                "image_seq_lens": [3, 2, 7],
                "num_frames": [2, 1],
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("video", 0), ("video", 1)]
            ),
        }
        metadata = unified.get_mm_item_metadata([], data)
        assert metadata is not None
        self.assertEqual(metadata.output_embedding_lengths, (5, 7))
        self.assertIsNone(metadata.encoder_token_lengths)
        image = {"pixel_values": torch.zeros(2, 4, 6), "image_seq_lens": [2, 4]}
        metadata = unified.get_mm_item_metadata([], {"image": image})
        self.assertEqual(metadata.output_embedding_lengths, (2, 4))
        self.assertIsNone(metadata.encoder_token_lengths)
        # Mixed modalities without an item order follow their prompt slots.
        unified._config = SimpleNamespace(image_token_id=7, audio_token_id=8)
        audio = {"audio_features": torch.zeros(1, 3, 4)}
        metadata = unified.get_mm_item_metadata(
            [7, 7, 0, 8, 8, 8, 0, 7, 7, 7, 7], {"image": image, "audio": audio}
        )
        self.assertEqual(metadata.item_refs, (("image", 0), ("audio", 0), ("image", 1)))
        self.assertEqual(metadata.output_embedding_lengths, (2, 3, 4))
        unified.mm_bidirectional_blocks = True
        order = [{"modality": m, "index": i} for m, i in reversed(metadata.item_refs)]
        with self.assertRaisesRegex(ValueError, "prompt item order"):
            unified.get_mm_item_metadata(
                [7, 7, 0, 8, 8, 8, 0, 7, 7, 7, 7], {"image": image, "audio": audio}, order
            )


@pytest.mark.cpu_only
def test_gemma4_media_tokenization_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import UserString

    from tokenizers import normalizers, pre_tokenizers, processors
    from transformers import BatchEncoding, Gemma4Processor, GemmaTokenizer

    markers = [
        "<|turn>",
        "<|tool_call>",
        "<|tool_response>",
        "<|image>",
        "<image|>",
        "<|audio>",
        "<audio|>",
    ]
    tokenizer = GemmaTokenizer(additional_special_tokens=markers)
    hf = Gemma4Processor.__new__(Gemma4Processor)
    monkeypatch.setattr(hf, "tokenizer", tokenizer, raising=False)
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "16")
    assert Gemma4InputProcessor.supports_tokenization_cache
    with mock.patch("transformers.AutoProcessor.from_pretrained", return_value=hf):
        plain = Gemma4InputProcessor(
            "unused", Gemma4Config(), tokenizer, enable_tokenization_cache=False
        )
        assert plain.processor.tokenizer is tokenizer
        proc = Gemma4InputProcessor(
            "unused", Gemma4Config(), tokenizer, enable_tokenization_cache=True
        )
    assert Gemma4UnifiedInputProcessor.media_tokenizer is None
    assert not Gemma4UnifiedInputProcessor.supports_tokenization_cache

    cached = proc.processor.tokenizer
    for image, side in (("<|image>foo<image|>", "left"), ("omitted", "right")):
        options = dict(padding=True, padding_side=side)
        prompt = [f"<bos><|turn>user\n{image}  hello<|turn>model\n<|audio>bar<audio|>"]
        result = cached(text=prompt, **options)
        assert isinstance(result, BatchEncoding)
        assert result == tokenizer(prompt, **options)
    assert (cached._cache.requests, cached._cache.hits) == (2, 1)
    cached(
        text=["<|turn><|tool_call><|tool_response><|image><image|><|audio><audio|>tail"],
        padding=True,
    )
    assert set(markers) <= cached._cache._segments.keys()
    with mock.patch.object(cached, "_tokenizer") as original:
        assert cached(text=["short"], **options) is original.return_value
        assert cached(prompt, text=prompt, **options) is original.return_value
        original.assert_called_with(prompt, text=prompt, **options)
        assert cached(prompt, prompt, text=prompt, **options) is original.return_value
        for override in (
            {"padding": False},
            {"padding_side": "unknown"},
            {"padding_side": UserString("left")},
            {"truncation": True},
        ):
            kwargs = {**options, **override}
            assert cached(text=prompt, **kwargs) is original.return_value
            original.assert_called_with(text=prompt, **kwargs)

    class CustomTokenizer(GemmaTokenizer):
        pass

    adapter = proc.media_tokenizer
    assert adapter is not None

    def reject(other: GemmaTokenizer) -> None:
        monkeypatch.setattr(hf, "tokenizer", other)
        adapter.install(hf)
        assert proc.processor.tokenizer is other

    other = mock.Mock(spec=Gemma4Processor, tokenizer=tokenizer)
    adapter.install(other)
    assert other.tokenizer is tokenizer
    reject(CustomTokenizer(additional_special_tokens=markers))
    unpadded = deepcopy(tokenizer)
    unpadded.pad_token = None
    reject(unpadded)
    for attribute, component in (
        ("pre_tokenizer", pre_tokenizers.Metaspace(prepend_scheme="first")),
        ("normalizer", normalizers.Lowercase()),
        ("post_processor", processors.TemplateProcessing(single="$A $A")),
    ):
        unsafe = deepcopy(tokenizer)
        setattr(unsafe.backend_tokenizer, attribute, component)
        reject(unsafe)

    tokenizer.backend_tokenizer.post_processor = None
    monkeypatch.setattr(hf, "tokenizer", tokenizer)
    adapter.install(hf)
    assert isinstance(proc.processor.tokenizer, adapter)


# ---------------------------------------------------------------------------
# Input processor (real tokenizer/processor — gated on LLM_MODELS_ROOT)
# ---------------------------------------------------------------------------


def _get_model_path():
    llm_models_root = os.environ.get("LLM_MODELS_ROOT")
    if not llm_models_root:
        return None

    model_subdirs = (
        "gemma/gemma-4-26B-A4B-it",
        "gemma4/gemma-4-26B-A4B-it",
    )
    for model_subdir in model_subdirs:
        model_path = os.path.join(llm_models_root, model_subdir)
        if os.path.isfile(os.path.join(model_path, "config.json")):
            return model_path
    return os.path.join(llm_models_root, model_subdirs[0])


MODEL_26B_PATH = _get_model_path()


def _model_available():
    if MODEL_26B_PATH is None:
        return False
    return os.path.isfile(os.path.join(MODEL_26B_PATH, "config.json"))


@pytest.mark.cpu_only
class TestGemma4InputProcessor(unittest.TestCase):
    """Tests for Gemma4InputProcessor with real model tokenizer/processor files."""

    @classmethod
    def setUpClass(cls):
        if not _model_available():
            raise unittest.SkipTest(f"Gemma4 model not found at {MODEL_26B_PATH}")

        from transformers import AutoConfig, AutoTokenizer

        cls.config = AutoConfig.from_pretrained(MODEL_26B_PATH)
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL_26B_PATH)

    def _make_processor(self):
        from tensorrt_llm._torch.models.modeling_gemma4mm import Gemma4InputProcessor

        return Gemma4InputProcessor(
            model_path=MODEL_26B_PATH,
            config=self.config,
            tokenizer=self.tokenizer,
            trust_remote_code=True,
        )

    def test_instantiation(self):
        """Input processor initializes with AutoProcessor."""
        proc = self._make_processor()
        self.assertIsNotNone(proc._processor)
        self.assertIsNotNone(proc._image_processor)
        self.assertEqual(proc.model_path, MODEL_26B_PATH)

    def test_text_only_processing(self):
        """Text-only input returns input_ids without multimodal data."""
        from tensorrt_llm.sampling_params import SamplingParams

        proc = self._make_processor()
        inputs = {"prompt": "Hello, how are you?"}
        sp = SamplingParams(max_tokens=10)
        input_ids, mm_data = proc(inputs, sp)

        self.assertIsInstance(input_ids, list)
        self.assertGreater(len(input_ids), 0)
        self.assertIsNone(mm_data)

    def test_image_processing(self):
        """Image input returns input_ids + pixel_values in multimodal data."""
        import numpy as np
        from PIL import Image

        from tensorrt_llm.sampling_params import SamplingParams

        proc = self._make_processor()
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))

        prompt = proc._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Describe."},
                    ],
                }
            ],
            add_generation_prompt=True,
        )
        inputs = {
            "prompt": prompt,
            "multi_modal_data": {"image": [img]},
        }
        sp = SamplingParams(max_tokens=10)
        input_ids, mm_data = proc(inputs, sp)

        self.assertIsInstance(input_ids, list)
        self.assertGreater(len(input_ids), 0)
        self.assertIsNotNone(mm_data)
        self.assertIn("multimodal_data", mm_data)
        self.assertIn("image", mm_data["multimodal_data"])
        img_data = mm_data["multimodal_data"]["image"]
        self.assertIn("pixel_values", img_data)
        self.assertEqual(img_data["pixel_values"].dim(), 3)

    def test_image_token_expansion(self):
        """Chat template expands <image> placeholder to image tokens."""
        import numpy as np
        from PIL import Image

        from tensorrt_llm.sampling_params import SamplingParams

        proc = self._make_processor()
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))

        prompt = proc._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "What is this?"},
                    ],
                }
            ],
            add_generation_prompt=True,
        )
        inputs = {
            "prompt": prompt,
            "multi_modal_data": {"image": [img]},
        }
        sp = SamplingParams(max_tokens=10)
        input_ids, _ = proc(inputs, sp)

        image_token_id = self.config.image_token_id
        image_count = sum(1 for t in input_ids if t == image_token_id)
        self.assertGreater(image_count, 0, "Expected image tokens in expanded input_ids")

    def test_multiple_images(self):
        """Multiple images are handled correctly."""
        import numpy as np
        from PIL import Image

        from tensorrt_llm.sampling_params import SamplingParams

        proc = self._make_processor()
        img1 = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        img2 = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))

        prompt = proc._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": "Compare these images."},
                    ],
                }
            ],
            add_generation_prompt=True,
        )
        inputs = {
            "prompt": prompt,
            "multi_modal_data": {"image": [img1, img2]},
        }
        sp = SamplingParams(max_tokens=10)
        input_ids, mm_data = proc(inputs, sp)

        self.assertIsNotNone(mm_data)
        pv = mm_data["multimodal_data"]["image"]["pixel_values"]
        self.assertEqual(pv.shape[0], 2)

    def test_item_metadata_matches_prompt_soft_tokens(self):
        """Each image's encoder item yields exactly the soft tokens of its prompt placeholder."""
        import numpy as np
        from PIL import Image

        from tensorrt_llm.sampling_params import SamplingParams

        proc = self._make_processor()
        images = [
            Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)),
            Image.fromarray(np.random.randint(0, 255, (320, 640, 3), dtype=np.uint8)),
        ]
        prompt = proc._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": "Compare these images."},
                    ],
                }
            ],
            add_generation_prompt=True,
        )
        input_ids, mm_data = proc(
            {"prompt": prompt, "multi_modal_data": {"image": images}},
            SamplingParams(max_tokens=10),
        )

        metadata = proc.get_mm_item_metadata(input_ids, mm_data["multimodal_data"])

        from itertools import groupby

        runs = [
            sum(1 for _ in group)
            for token, group in groupby(input_ids)
            if token == self.config.image_token_id
        ]
        self.assertEqual(list(metadata.output_embedding_lengths), runs)
        self.assertEqual(
            sum(metadata.output_embedding_lengths),
            sum(1 for token in input_ids if token == self.config.image_token_id),
        )

    def test_torch_tensor_image(self):
        """Torch tensor images disable rescaling."""
        from tensorrt_llm.sampling_params import SamplingParams

        proc = self._make_processor()
        img_tensor = torch.randn(3, 224, 224)

        prompt = proc._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Describe."},
                    ],
                }
            ],
            add_generation_prompt=True,
        )
        inputs = {
            "prompt": prompt,
            "multi_modal_data": {"image": [img_tensor]},
        }
        sp = SamplingParams(max_tokens=10)
        input_ids, mm_data = proc(inputs, sp)

        self.assertIsNotNone(mm_data)
        self.assertIn("pixel_values", mm_data["multimodal_data"]["image"])

    def test_processor_properties(self):
        """Verify processor property accessors."""
        proc = self._make_processor()
        self.assertIs(proc.config, self.config)
        self.assertIs(proc.tokenizer, self.tokenizer)
        self.assertEqual(proc.model_path, MODEL_26B_PATH)
        self.assertIsNotNone(proc.processor)

    def test_audio_processing(self):
        """Audio input returns input_ids + audio_features in multimodal data."""
        import numpy as np

        from tensorrt_llm.sampling_params import SamplingParams

        proc = self._make_processor()
        audio = np.random.randn(16000).astype(np.float32)

        prompt = proc._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio"},
                        {"type": "text", "text": "Transcribe the audio."},
                    ],
                }
            ],
            add_generation_prompt=True,
        )
        inputs = {
            "prompt": prompt,
            "multi_modal_data": {"audio": [audio]},
        }
        sp = SamplingParams(max_tokens=10)
        input_ids, mm_data = proc(inputs, sp)

        self.assertIsInstance(input_ids, list)
        self.assertIsNotNone(mm_data)
        self.assertIn("multimodal_data", mm_data)
        self.assertIn("audio", mm_data["multimodal_data"])
        audio_data = mm_data["multimodal_data"]["audio"]
        self.assertIn("audio_features", audio_data)
        self.assertEqual(audio_data["audio_features"].dim(), 3)

    def test_audio_token_expansion(self):
        """Audio placeholder expands to audio soft-token positions."""
        import numpy as np

        from tensorrt_llm.sampling_params import SamplingParams

        audio_token_id = getattr(self.config, "audio_token_id", None)
        if audio_token_id is None:
            self.skipTest("Model config has no audio_token_id")

        proc = self._make_processor()
        audio = np.random.randn(16000).astype(np.float32)

        prompt = proc._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio"},
                        {"type": "text", "text": "Transcribe the audio."},
                    ],
                }
            ],
            add_generation_prompt=True,
        )
        inputs = {
            "prompt": prompt,
            "multi_modal_data": {"audio": [audio]},
        }
        sp = SamplingParams(max_tokens=10)
        input_ids, _ = proc(inputs, sp)

        audio_count = sum(1 for t in input_ids if t == audio_token_id)
        self.assertGreater(audio_count, 0, "Expected audio soft tokens in expanded input_ids")

    def test_audio_input_normalization(self):
        """_normalize_audio_inputs downmixes stereo and resamples."""
        import numpy as np

        from tensorrt_llm._torch.models.modeling_gemma4mm import _normalize_audio_inputs

        sr_src = 48000
        dur_sec = 0.5
        stereo = np.random.randn(int(sr_src * dur_sec), 2).astype(np.float32)
        normalized = _normalize_audio_inputs([(stereo, sr_src)], target_sr=16000)
        self.assertEqual(len(normalized), 1)
        arr = normalized[0]
        self.assertEqual(arr.ndim, 1)
        self.assertEqual(arr.dtype, np.float32)
        self.assertAlmostEqual(arr.size, 8000, delta=4)

    def test_audio_input_torch_tensor(self):
        """_normalize_audio_inputs accepts torch tensors."""
        import numpy as np

        from tensorrt_llm._torch.models.modeling_gemma4mm import _normalize_audio_inputs

        tensor = torch.randn(8000)
        normalized = _normalize_audio_inputs([tensor], target_sr=16000)
        self.assertEqual(normalized[0].dtype, np.float32)
        self.assertEqual(normalized[0].ndim, 1)
        self.assertEqual(normalized[0].size, 8000)

    def test_unknown_mm_modality_rejected(self):
        """Passing an unknown modality key raises KeyError."""
        from tensorrt_llm.sampling_params import SamplingParams

        proc = self._make_processor()
        inputs = {
            "prompt": "<|placeholder|>",
            "multi_modal_data": {"point_cloud": object()},
        }
        sp = SamplingParams(max_tokens=10)
        with self.assertRaises(KeyError):
            proc(inputs, sp)

    def test_video_processing_returns_pixel_values(self):
        """With sampling disabled, all delivered frames produce pixel values
        and expanded video soft tokens in input_ids.
        """
        from tensorrt_llm.sampling_params import SamplingParams

        proc = self._make_processor()
        if not hasattr(proc._processor, "video_processor"):
            self.skipTest("Processor has no video_processor")

        frames = [torch.randint(0, 256, (3, 180, 320), dtype=torch.uint8) for _ in range(40)]
        VideoData = type("VideoData", (), {})
        vd = VideoData()
        vd.frames = frames

        prompt = proc._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video"},
                        {"type": "text", "text": "Describe."},
                    ],
                }
            ],
            add_generation_prompt=True,
        )
        inputs = {
            "prompt": prompt,
            "multi_modal_data": {"video": [vd]},
            "mm_processor_kwargs": {"do_sample_frames": False},
        }
        sp = SamplingParams(max_tokens=10)
        input_ids, mm_data = proc(inputs, sp)

        self.assertIsNotNone(mm_data)
        self.assertIn("video", mm_data["multimodal_data"])
        video_data = mm_data["multimodal_data"]["video"]
        self.assertIn("pixel_values", video_data)
        self.assertEqual(video_data["pixel_values"].dim(), 3)
        self.assertEqual(video_data["pixel_values"].shape[0], len(frames))
        self.assertEqual(video_data["num_frames"], [len(frames)])
        metadata = proc.get_mm_item_metadata(input_ids, mm_data["multimodal_data"])
        self.assertEqual(len(metadata.output_embedding_lengths), 1)

        video_token_id = self._video_token_id()
        if video_token_id is not None:
            actual_video_tokens = sum(1 for t in input_ids if t == video_token_id)
            self.assertGreater(
                actual_video_tokens,
                0,
                "Expected video soft tokens in expanded input_ids",
            )
            self.assertEqual(
                metadata.output_embedding_lengths[0],
                actual_video_tokens,
                "Expected one timestamp and soft-token block per supplied frame",
            )

    def test_non_square_video_requires_pooling_aligned_patches(self):
        """Resized frames have matching soft tokens and encoder item lengths."""
        from PIL import Image

        proc = self._make_processor()
        if not hasattr(proc._processor, "video_processor"):
            self.skipTest("Processor has no video_processor")

        video_processor = proc._processor.video_processor
        patch_size = int(video_processor.patch_size)
        pooling_kernel_size = int(video_processor.pooling_kernel_size)
        patch_grid_height = 2 * pooling_kernel_size + 1
        patch_grid_width = 3 * pooling_kernel_size + 1
        height = patch_grid_height * patch_size
        width = patch_grid_width * patch_size
        frames = [Image.new("RGB", (width, height)) for _ in range(2)]

        prompt = proc._processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "video"}]}], add_generation_prompt=True
        )
        inputs = {"prompt": prompt, "multi_modal_data": {"video": [frames]}}
        ids, extra = proc(inputs, None)
        metadata = proc.get_mm_item_metadata(ids, extra["multimodal_data"])
        video_tokens = ids.count(self._video_token_id())
        self.assertGreater(video_tokens, 0)
        self.assertEqual(metadata.output_embedding_lengths, (video_tokens,))

        with mock.patch.object(video_processor, "do_resize", False):
            ids, extra = proc(inputs, None)
            with self.assertRaisesRegex(ValueError, "valid patches"):
                proc.get_mm_item_metadata(ids, extra["multimodal_data"])

    def _video_token_id(self):
        return getattr(self.config, "video_token_id", None)


# ---------------------------------------------------------------------------
# Tier 2 — Full LLM+vision E2E via shared TestModelingMultimodal skeleton.
# ---------------------------------------------------------------------------
#
# Reuses ``test_modeling_multimodal.TestModelingMultimodal`` (the abstract
# base used by qwen3vl / nemotron_h_multimodal / etc.). Mirrors the qwen3vl
# pattern: provide config + class hooks, gate on LLM_MODELS_ROOT.
#
# Audio scenarios are intentionally not included — audio tower refactor is
# follow-up work.


_GEMMA4_E2E_PATH = _get_model_path()


def _gemma4_e2e_model_available() -> bool:
    if _GEMMA4_E2E_PATH is None or not os.path.isfile(
        os.path.join(_GEMMA4_E2E_PATH, "config.json")
    ):
        return False
    # The shared multimodal skeleton's default `get_raw_test_inputs` reads
    # ``{LLM_MODELS_ROOT}/multimodals/test_data/seashore.png``; gate on that
    # too so the test reports skipped instead of failing in CI environments
    # where multimodal test fixtures aren't mirrored.
    test_img = os.path.join(
        os.environ["LLM_MODELS_ROOT"],
        "multimodals",
        "test_data",
        "seashore.png",
    )
    return os.path.isfile(test_img)


# Reduced-layer text+vision config for E2E. Real ``_name_or_path`` so the
# input processor + tokenizer pick up the genuine Gemma4 processor files;
# attention head_dim follows the existing dummy-config recipe in
# ``test_gemma4_e2e_dummy.py`` (128 / 256 for TRTLLM FMHA compatibility).
GEMMA4_E2E_CONFIG = {
    "architectures": ["Gemma4ForConditionalGeneration"],
    "model_type": "gemma4",
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": True,
    # HF Gemma4 (transformers 5.5.3) does not advertise SDPA support; pin
    # to eager so PreTrainedModel.__init__ does not raise on dispatch check.
    "_attn_implementation": "eager",
    # Match the real processor output used by this E2E.
    "image_token_id": 258880,
    "audio_token_id": 262273,
    "video_token_id": 262146,
    "boi_token_index": 255999,
    "eoi_token_index": 256000,
    "boa_token_index": 256001,
    "eoa_token_index": 256002,
    "_name_or_path": _GEMMA4_E2E_PATH or "",
    "text_config": {
        "model_type": "gemma4_text",
        "vocab_size": 262400,
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "global_head_dim": 256,
        "num_global_key_value_heads": 4,
        "hidden_activation": "gelu_pytorch_tanh",
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "sliding_window": 1024,
        "attention_k_eq_v": False,
        "enable_moe_block": False,
        "num_kv_shared_layers": 0,
        "hidden_size_per_layer_input": 0,
        "use_double_wide_mlp": False,
        "final_logit_softcapping": None,
        # Exercise the custom mask for image-token blocks.
        "use_bidirectional_attention": "vision",
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": True,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
    },
    "vision_config": {
        "model_type": "gemma4_vision",
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 72,
        "hidden_activation": "gelu_pytorch_tanh",
        "rms_norm_eps": 1e-6,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "position_embedding_size": 10240,
        "use_clipped_linears": False,
        "standardize": True,
        "torch_dtype": "bfloat16",
    },
}


@pytest.mark.skipif(
    not _gemma4_e2e_model_available(),
    reason=(
        "LLM_MODELS_ROOT not set or Gemma4 model not available — "
        "E2E generation requires real tokenizer/processor files."
    ),
)
class TestGemma4MultimodalE2E(unittest.TestCase):
    """Full LLM + vision execution via the shared multimodal skeleton.

    Implemented as a thin wrapper around ``TestModelingMultimodal`` so we
    reuse the standardized context+generation phases and KV cache setup.
    Component tests above cover HF numerical parity; this test targets the
    fused TRTLLM runtime path because full-vocabulary random-weight BF16
    parity is numerically unstable across the fused and eager implementations.
    """

    # The actual abstract base + skeleton live in
    # ``test_modeling_multimodal``. Importing it pulls in helpers that depend
    # on ``utils.llm_data.llm_models_root`` — they only load when the gate
    # above passes.

    def test_image_scenarios(self):
        from test_modeling_multimodal import MultimodalScenario, TestModelingMultimodal

        from tensorrt_llm._torch.models.checkpoints.hf.gemma4_weight_mapper import (
            Gemma4HfWeightMapper,
        )

        class _Gemma4E2EImpl(TestModelingMultimodal):
            def get_model_config(self) -> Dict:
                return deepcopy(GEMMA4_E2E_CONFIG)

            def get_trtllm_model_class(self) -> Type:
                return Gemma4ForConditionalGeneration

            def get_hf_model_class(self) -> Type:
                return HFGemma4ForConditionalGeneration

            def get_weight_mapper_class(self) -> Type:
                return Gemma4HfWeightMapper

            def get_model_type(self) -> str:
                return "gemma4"

            def get_model_config_class(self) -> Type:
                return Gemma4Config

            @property
            def skip_hf_inference(self) -> bool:
                return True

            def get_kv_cache_manager(
                self,
                dtype,
                config,
                tokens_per_block,
                max_seq_len,
                batch_size,
                num_blocks,
            ):
                del dtype, max_seq_len
                from _gemma_test_utils import build_gemma4_kv_cache_manager

                return build_gemma4_kv_cache_manager(
                    config.text_config,
                    num_blocks=num_blocks,
                    tokens_per_block=tokens_per_block,
                    batch_size=batch_size,
                )

            def get_scenarios(self) -> List[MultimodalScenario]:
                # Single sanity-image scenario for the in-PR test list.
                # CUDA-graph / chunked-prefill / kv-cache-reuse permutations
                # are tracked separately in the integration test list.
                return [
                    MultimodalScenario(
                        modality="image",
                        use_cuda_graph=False,
                        chunked_prefill=False,
                        kv_cache_reuse=False,
                    ),
                ]

        # TestModelingMultimodal is abstract — instantiate a dynamic
        # subclass and run only ``test_all`` to keep the surface minimal.
        runner = _Gemma4E2EImpl("test_all")
        runner.setUp()
        try:
            runner.test_all()
        finally:
            runner.tearDown()


class TestGemma4VisionHeadDimPadding(unittest.TestCase):
    """Head_dim 72 (26B/31B vision) gets zero-padded to 80 so the trtllm-gen
    FMHA dispatcher finds a matching cubin (sm100a ships H64/H80/H128/H256/H512;
    no H72). qkv_proj/o_proj weights pad along the head dim; norm + RoPE run
    on the unpadded HF channels; the padded last channels stay zero through
    the kernel and don't contribute to the output (zero × anything = 0 in
    both QK^T and softmax(QK^T)V).

    Without this padding, vision attention falls into the unfused MHA path
    (``Fall back to unfused MHA``) with O(B × T²) workspace, OOMing 26B/31B
    MMMU at LLM-scale ``max_num_requests``.
    """

    HEAD_DIM_72_CONFIG = {
        # nh=2, head_dim=72 → hidden_size=144. Small enough to run on CPU/GPU
        # quickly while exercising the 72→80 padding path.
        "hidden_size": 144,
        "intermediate_size": 288,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 72,
        "hidden_activation": "gelu_pytorch_tanh",
        "rms_norm_eps": 1e-6,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "position_embedding_size": 1024,
        "use_clipped_linears": False,
        "standardize": True,
        "model_type": "gemma4_vision",
    }

    def test_attention_overrides_head_dim_to_80(self):
        """``Gemma4VisionAttention`` should pad HF head_dim=72 to kernel
        head_dim=80 at init; qkv_proj weight dim should reflect padded size."""
        vision_cfg = Gemma4VisionConfig(**self.HEAD_DIM_72_CONFIG)
        trt_tower = _build_trt_vision_tower(vision_cfg)
        attn = trt_tower.encoder.layers[0].self_attn

        self.assertEqual(attn.hf_head_dim, 72)
        self.assertEqual(attn.head_dim, 80)
        self.assertEqual(attn.head_dim_pad, 8)
        # qkv_proj fused: q_size + 2*kv_size = nh*80 + 2*nkv*80 = (2 + 2*2)*80 = 480.
        expected_qkv_out = (
            vision_cfg.num_attention_heads + 2 * vision_cfg.num_key_value_heads
        ) * attn.head_dim
        self.assertEqual(attn.qkv_proj.weight.shape[0], expected_qkv_out)
        # q_norm operates on unpadded HF head_dim (72).
        self.assertEqual(attn.q_norm.weight.shape[0], 72)

    def test_attention_no_pad_when_head_dim_supported(self):
        """Head_dim already in FMHA cubin set (64) → padding is a no-op."""
        cfg_dict = deepcopy(SMALL_VISION_CONFIG)
        cfg_dict["head_dim"] = 64
        cfg_dict["hidden_size"] = 64 * cfg_dict["num_attention_heads"]
        vision_cfg = Gemma4VisionConfig(**cfg_dict)
        trt_tower = _build_trt_vision_tower(vision_cfg)
        attn = trt_tower.encoder.layers[0].self_attn

        self.assertEqual(attn.hf_head_dim, 64)
        self.assertEqual(attn.head_dim, 64)
        self.assertEqual(attn.head_dim_pad, 0)

    @torch.no_grad()
    def test_load_weights_zero_pads_qkv_and_o_proj(self):
        """Weight load should pad q/k/v_proj (rows) and o_proj (cols) head dim
        72→80 with zeros; the appended slices must be exactly zero."""
        vision_cfg = Gemma4VisionConfig(**self.HEAD_DIM_72_CONFIG)
        hf_tower = HFGemma4VisionModel(vision_cfg).to("cuda").to(torch.float32).eval()
        trt_tower = _build_trt_vision_tower(vision_cfg)
        trt_tower.load_weights(dict(hf_tower.state_dict()))

        nh = vision_cfg.num_attention_heads
        for layer in trt_tower.encoder.layers:
            qkv_w = layer.self_attn.qkv_proj.weight.data
            # qkv_proj.weight shape: ((nh + 2*nkv) * 80, hidden_size).
            # Reshape to (heads_total, 80, hidden); last 8 channels of each
            # head must be exactly zero (zero-pad from load_weights).
            heads_total = nh + 2 * vision_cfg.num_key_value_heads
            qkv_w_3d = qkv_w.view(heads_total, 80, -1)
            self.assertTrue(
                torch.all(qkv_w_3d[:, 72:, :] == 0),
                "qkv_proj.weight last 8 channels per head must be zero (padding)",
            )

            o_w = layer.self_attn.o_proj.weight.data
            # o_proj.weight shape: (hidden_size, nh * 80) — pad last 8 cols per head.
            o_w_3d = o_w.view(-1, nh, 80)
            self.assertTrue(
                torch.all(o_w_3d[:, :, 72:] == 0),
                "o_proj.weight last 8 cols per head must be zero (padding)",
            )

    @torch.no_grad()
    def test_forward_parity_head_dim_72(self):
        """HF ↔ TRT forward parity at head_dim=72 with padding-to-80 dance.

        The zero-pad math is mathematically equivalent to unpadded HF
        computation: zeros in q/k don't contribute to QK^T, zeros in v
        produce zero output channels, zeros in o_proj's last columns ignore
        those zero channels. Same fp32 tolerance as the head_dim=32 parity
        test (``test_forward_parity_no_clamp``).
        """
        vision_cfg = Gemma4VisionConfig(**self.HEAD_DIM_72_CONFIG)

        hf_tower = HFGemma4VisionModel(vision_cfg).to("cuda").to(torch.float32).eval()
        trt_tower = _build_trt_vision_tower(vision_cfg)
        trt_tower.load_weights(dict(hf_tower.state_dict()))

        pv, pos, output_length = _make_dummy_pixel_input(vision_cfg)
        with torch.inference_mode():
            hf_out = hf_tower(pv, pos, output_length=output_length).last_hidden_state
            trt_out = trt_tower(pv, pos, output_length=output_length).last_hidden_state

        hf_flat = hf_out.reshape(-1, vision_cfg.hidden_size)
        self.assertEqual(hf_flat.shape, trt_out.shape)
        diff = (hf_flat - trt_out).abs()
        atol, rtol = 5e-2, 5e-2
        self.assertTrue(
            torch.allclose(hf_flat, trt_out, atol=atol, rtol=rtol),
            f"head_dim=72 padded-to-80 diverges from HF: "
            f"max diff={diff.max().item():.4f} mean diff={diff.mean().item():.4f}",
        )


def _reference_audio_blocked_mask(
    output_mask: torch.Tensor,
    chunk_size: int,
    ctx_left: int,
    ctx_right: int,
) -> torch.Tensor:
    """Reference O(B*T^2) 4D->5D local attention mask matching HF Gemma4AudioModel."""
    import torch.nn.functional as F

    batch_size, seq_len = output_mask.shape
    device = output_mask.device
    max_past = ctx_left - 1
    max_future = ctx_right

    valid = output_mask.bool()
    valid_4d = valid.unsqueeze(1).unsqueeze(2) & valid.unsqueeze(1).unsqueeze(-1)
    idx = torch.arange(seq_len, device=device)
    rel = idx.unsqueeze(0) - idx.unsqueeze(1)
    window = (rel >= -max_past) & (rel <= max_future)
    mask_4d = valid_4d & window.unsqueeze(0).unsqueeze(0)

    num_blocks = (seq_len + chunk_size - 1) // chunk_size
    padded_seq_len = num_blocks * chunk_size
    pad_amount = padded_seq_len - seq_len
    mask_4d = F.pad(mask_4d, (0, pad_amount, 0, pad_amount), value=False)
    mask_5d = mask_4d.reshape(batch_size, 1, num_blocks, chunk_size, padded_seq_len)
    mask_5d = F.pad(mask_5d, (max_past, max_future), value=False)
    block_starts = torch.arange(num_blocks, device=device) * chunk_size
    offsets = torch.arange(chunk_size + max_past + max_future, device=device)
    kv_indices = (block_starts[:, None] + offsets[None, :])[None, None, :, None, :].expand(
        batch_size, 1, -1, chunk_size, -1
    )
    return mask_5d.gather(-1, kv_indices)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("seq_len", "chunk_size", "ctx_left", "ctx_right"),
    [
        (1, 4, 1, 0),
        (5, 4, 3, 2),
        (12, 4, 5, 0),
        (17, 6, 8, 3),
        (25, 12, 13, 0),
    ],
)
def test_gemma4_audio_blocked_local_mask_matches_4d_reference(
    seq_len: int, chunk_size: int, ctx_left: int, ctx_right: int
) -> None:
    """Direct 5D local mask matches dense 4D->5D semantics across padding and window bounds."""
    from tensorrt_llm._torch.models.modeling_gemma4_audio import Gemma4AudioModel

    model = Gemma4AudioModel.__new__(Gemma4AudioModel)
    model.config = SimpleNamespace(
        attention_chunk_size=chunk_size,
        attention_context_left=ctx_left,
        attention_context_right=ctx_right,
    )
    rng = torch.Generator().manual_seed(seq_len * 31 + chunk_size * 7 + ctx_left * 3 + ctx_right)
    # Include mixed valid/invalid frames, trailing pad, and an all-False sequence.
    output_mask = torch.rand((3, seq_len), generator=rng) > 0.3
    output_mask[0, :] = True
    output_mask[1, seq_len // 2 :] = False
    output_mask[2, :] = False

    actual = model._build_blocked_local_mask(
        output_mask, seq_len=seq_len, device=output_mask.device
    )
    expected = _reference_audio_blocked_mask(output_mask, chunk_size, ctx_left, ctx_right)
    assert actual.dtype == torch.bool
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


class _TrackMaxNumel(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.max_numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            self.max_numel = max(self.max_numel, out.numel())
        elif isinstance(out, (tuple, list)):
            for item in out:
                if isinstance(item, torch.Tensor):
                    self.max_numel = max(self.max_numel, item.numel())
        return out


@pytest.mark.cpu_only
def test_gemma4_audio_blocked_local_mask_avoids_quadratic_4d_allocation() -> None:
    """Direct 5D mask never allocates an O(B * T^2) dense matrix for long audio sequences."""
    from tensorrt_llm._torch.models.modeling_gemma4_audio import Gemma4AudioModel

    model = Gemma4AudioModel.__new__(Gemma4AudioModel)
    model.config = SimpleNamespace(
        attention_chunk_size=12,
        attention_context_left=13,
        attention_context_right=0,
    )
    seq_len = 512
    output_mask = torch.ones((2, seq_len), dtype=torch.bool)
    tracker = _TrackMaxNumel()
    with tracker:
        mask_5d = model._build_blocked_local_mask(
            output_mask, seq_len=seq_len, device=torch.device("cpu")
        )
    num_blocks = (seq_len + 11) // 12
    assert mask_5d.shape == (2, 1, num_blocks, 12, 24)
    # Dense 4D [2, 1, 512, 512] would allocate 524,288 elements; every intermediate
    # stays strictly bounded by the 5D output size (~25K elements).
    assert tracker.max_numel == mask_5d.numel()
    assert tracker.max_numel < seq_len * seq_len


@pytest.mark.cpu_only
@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gemma4_vision_pooler_matches_one_hot_reference(
    monkeypatch, k: int, dtype: torch.dtype
) -> None:
    """Linear index_add_ vision pooler matches one-hot matmul reference without calling F.one_hot."""
    import torch.nn.functional as F

    from tensorrt_llm._torch.models.modeling_gemma4_vision import Gemma4VisionPooler

    pooler = Gemma4VisionPooler(SimpleNamespace(hidden_size=16))
    grid_w, grid_h = 2 * k, 3 * k
    seq_len = grid_w * grid_h
    output_length = seq_len // (k * k)

    # Batch item 0: full valid grid. Batch item 1: smaller valid sub-grid with -1 padding.
    xs = torch.arange(grid_w).repeat(grid_h)
    ys = torch.arange(grid_h).repeat_interleave(grid_w)
    full_pos = torch.stack([xs, ys], dim=-1)

    sub_w, sub_h = k, 2 * k
    sub_xs = torch.arange(sub_w).repeat(sub_h)
    sub_ys = torch.arange(sub_h).repeat_interleave(sub_w)
    sub_valid = torch.stack([sub_xs, sub_ys], dim=-1)
    padded_pos = torch.full((seq_len, 2), -1, dtype=torch.long)
    padded_pos[: sub_valid.shape[0]] = sub_valid

    pixel_position_ids = torch.stack([full_pos, padded_pos], dim=0)
    padding_positions = (pixel_position_ids == -1).all(dim=-1)

    rng = torch.Generator().manual_seed(123 + k)
    hidden_states = torch.randn((2, seq_len, 16), generator=rng).to(dtype)

    # Compute dense one-hot reference before disabling F.one_hot.
    masked_hidden = hidden_states.masked_fill(padding_positions.unsqueeze(-1), 0.0)
    clamped = pixel_position_ids.clamp(min=0)
    max_x = clamped[..., 0].max(dim=-1, keepdim=True)[0] + 1
    kidx = torch.div(clamped, k, rounding_mode="floor")
    kidx = kidx[..., 0] + (max_x // k) * kidx[..., 1]
    ref_weights = F.one_hot(kidx.long(), output_length).float() / (k * k)
    ref_out = (ref_weights.transpose(1, 2) @ masked_hidden.float()).to(
        dtype
    ) * pooler.root_hidden_size
    ref_mask = torch.logical_not((ref_weights == 0).all(dim=1))

    def forbid_one_hot(*args, **kwargs):
        raise AssertionError("Gemma4VisionPooler must not materialize a dense F.one_hot matrix")

    monkeypatch.setattr(F, "one_hot", forbid_one_hot)
    actual_out, actual_mask = pooler(
        hidden_states, pixel_position_ids, padding_positions, output_length=output_length
    )

    assert actual_out.dtype == dtype
    assert torch.equal(actual_mask, ref_mask)
    # Item 1 only populates (sub_h // k) * (sub_w // k) = 2 bins (bin 0 also gets padded (-1->0)
    # slots, matching HF's clamp(min=0) behavior); remaining bins must stay False in mask and 0
    # in output.
    assert not actual_mask[1, 2:].any()
    assert torch.all(actual_out[1, 2:] == 0)
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual_out, ref_out, atol=atol, rtol=rtol)

    # Guard against any O(B * N * output_length) dense-weights intermediate (not just F.one_hot):
    # on a 16x16 grid with k=2 and H=16, input has 8,192 elems while dense weights need 32,768.
    if k == 2 and dtype == torch.float32:
        lg_w = lg_h = 16
        lg_n = lg_w * lg_h
        lg_len = lg_n // (k * k)
        lg_xs = torch.arange(lg_w).repeat(lg_h)
        lg_ys = torch.arange(lg_h).repeat_interleave(lg_w)
        lg_pos = torch.stack([lg_xs, lg_ys], dim=-1).unsqueeze(0).expand(2, -1, -1).contiguous()
        lg_pad = torch.zeros((2, lg_n), dtype=torch.bool)
        lg_hidden = torch.randn((2, lg_n, 16), dtype=torch.float32)
        lg_tracker = _TrackMaxNumel()
        with lg_tracker:
            pooler(lg_hidden, lg_pos, lg_pad, output_length=lg_len)
        assert lg_tracker.max_numel <= lg_hidden.numel()
        assert lg_tracker.max_numel < 2 * lg_n * lg_len


def _reference_gemma_mask(types: list[int], prefix_len: int, window: int | None) -> torch.Tensor:
    """AND(sliding window, OR(causal, same image)) for each new token."""
    blobs = [0] * prefix_len + list(
        itertools.accumulate(int(t != prev) for prev, t in zip([-1, *types[:-1]], types))
    )
    total_len = prefix_len + len(types)
    mask = torch.zeros(len(types), total_len, dtype=torch.bool)
    for row, token_type in enumerate(types):
        query = prefix_len + row
        for key in range(total_len):
            same_image = token_type in (1, 2) and blobs[key] == blobs[query]
            in_window = window is None or key > query - window
            mask[row, key] = in_window and (key <= query or same_image)
    return mask


@pytest.mark.parametrize("prefix_len", [0, 3])
@pytest.mark.parametrize("window", [None, 4])
@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_only),
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
        ),
    ],
)
def test_gemma_sliding_window_limits_long_images(device, window, prefix_len) -> None:
    """The window applies inside images that are longer than the window."""
    from tensorrt_llm._torch.models.modeling_gemma3 import (
        build_gemma_attention_mask,
        build_gemma_context_variable_window,
    )

    types = [0, 0] + [1] * 9 + [0] * 3 + [1] * 6 + [2] * 5 + [0]
    token_types = torch.tensor(types, device=device)
    expected = _reference_gemma_mask(types, prefix_len, window)

    starts, ends = build_gemma_context_variable_window(token_types, window, prefix_len)
    keys = torch.arange(prefix_len + len(types), device=device)
    bounds_mask = (keys >= starts[:, None]) & (keys <= ends[:, None])
    assert torch.equal(bounds_mask.cpu(), expected)

    if device == "cuda":  # The dense mask builder is a Triton kernel.
        mask = build_gemma_attention_mask(token_types, [len(types)], [prefix_len], window)
        assert torch.equal(mask.view(expected.shape).cpu(), expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "context_lens, cached_lens, supported, expected",
    [
        ([2048], None, True, False),  # Short context: the dense mask is cheap.
        ([16384], None, True, True),  # Long context: use per-query bounds.
        ([46341], None, True, True),  # The dense mask would overflow int32.
        ([46341], None, False, False),  # Unsupported layer: keep the dense mask.
        ([2048], [6143], True, False),  # One token below the cutoff.
        ([2048], [6144], True, True),  # Cached tokens also enlarge the dense mask.
        # The rule weights each context by its new tokens.
        ([2048, 6144], [12287, 0], True, False),
        ([2048, 6144], [12288, 0], True, True),
    ],
)
@pytest.mark.parametrize("kv_shared", [False, True])
def test_gemma4_flashinfer_variable_window_selection(
    context_lens, cached_lens, supported, expected, kv_shared
) -> None:
    from tensorrt_llm._torch.attention.backends import FlashInferAttentionMetadata
    from tensorrt_llm._torch.models import modeling_gemma4
    from tensorrt_llm._torch.models.modeling_gemma4 import Gemma4ForCausalLM

    def make_layer(is_kv_shared_layer):
        attn = SimpleNamespace(supports_variable_window=lambda _: supported)
        return SimpleNamespace(
            is_sliding=True,
            is_kv_shared_layer=is_kv_shared_layer,
            self_attn=SimpleNamespace(attn=attn),
        )

    # A KV-shared sliding layer cannot use bounds, so the batch keeps the dense mask.
    layers = [make_layer(False), make_layer(kv_shared)]
    expected = expected and not kv_shared
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    metadata = mock.Mock(spec=FlashInferAttentionMetadata)
    metadata.is_cuda_graph = False
    metadata.num_contexts = len(context_lens)
    metadata.context_lens = torch.tensor(context_lens, dtype=torch.int32)
    metadata.kv_cache_params = (
        None if cached_lens is None else SimpleNamespace(num_cached_tokens_per_seq=cached_lens)
    )
    with mock.patch.object(modeling_gemma4, "is_torch_compiling", return_value=False):
        assert Gemma4ForCausalLM._use_variable_window_attention(model, metadata) is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "backend, sm100f, head_dim, warns",
    [
        ("TRTLLM", False, 512, True),
        ("TRTLLM", False, 256, False),
        ("TRTLLM", True, 512, False),
        ("FLASHINFER", False, 512, False),
    ],
)
def test_gemma4_trtllm_backend_warning(backend, sm100f, head_dim, warns) -> None:
    from tensorrt_llm._torch.models import modeling_gemma4
    from tensorrt_llm._torch.models.modeling_gemma4 import Gemma4ForCausalLM

    model_config = SimpleNamespace(
        attn_backend=backend,
        pretrained_config=SimpleNamespace(
            head_dim=head_dim,
            global_head_dim=head_dim,
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
        ),
    )
    with (
        mock.patch.object(modeling_gemma4, "is_sm_100f", return_value=sm100f),
        mock.patch.object(modeling_gemma4.logger, "warning") as warning,
    ):
        Gemma4ForCausalLM._check_attn_backend(model_config)
    assert warning.called is warns


@pytest.mark.cpu_only
@pytest.mark.parametrize("head_dims, warns", [((256, 512), True), ((256, 256), False)])
def test_gemma4_trtllm_backend_warning_reads_per_layer_head_dim(head_dims, warns) -> None:
    from tensorrt_llm._torch.models import modeling_gemma4
    from tensorrt_llm._torch.models.modeling_gemma4 import Gemma4ForCausalLM

    class PerLayerConfig:
        num_hidden_layers = len(head_dims)
        per_layer_config = [SimpleNamespace(head_dim=head_dim) for head_dim in head_dims]

        @property
        def head_dim(self):
            raise RuntimeError("head_dim is ambiguous on the global config")

    model_config = SimpleNamespace(attn_backend="TRTLLM", pretrained_config=PerLayerConfig())
    with (
        mock.patch.object(modeling_gemma4, "is_sm_100f", return_value=False),
        mock.patch.object(modeling_gemma4.logger, "warning") as warning,
    ):
        Gemma4ForCausalLM._check_attn_backend(model_config)
    assert warning.called is warns


if __name__ == "__main__":
    unittest.main()
