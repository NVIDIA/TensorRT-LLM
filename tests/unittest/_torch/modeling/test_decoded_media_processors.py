# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import BatchFeature

from tensorrt_llm._torch.models import modeling_vila
from tensorrt_llm._torch.models.modeling_gemma3vl import Gemma3InputProcessor
from tensorrt_llm._torch.models.modeling_hyperclovax import HCXVisionInputProcessor
from tensorrt_llm._torch.models.modeling_llama import Llama4InputProcessor
from tensorrt_llm._torch.models.modeling_phi4mm import (
    _AUDIO_SPECIAL_TOKEN_ID,
    _IMAGE_SPECIAL_TOKEN_ID,
    Phi4MMInputProcessor,
)
from tensorrt_llm.inputs.multimodal import get_multimodal_item_metadata
from tensorrt_llm.inputs.multimodal_data import VideoData
from tensorrt_llm.inputs.registry import create_input_processor_with_hash
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def test_llama4_rescales_decoded_png():
    png = BytesIO()
    image = Image.new("RGB", (4, 8))
    image.save(png, format="PNG")
    adapter = Mock(image_token_index=5, image_token_end_index=6)
    adapter.processor.return_value = {
        "input_ids": torch.tensor([[1, 5, 5, 6, 2, 5, 5, 5, 6]]),
        "pixel_values": torch.zeros(1),
    }
    with Image.open(png) as decoded_png:
        _, extra = Llama4InputProcessor.call_with_text_prompt(
            adapter, {"multi_modal_data": {"image": [decoded_png, image]}}, SamplingParams()
        )
    assert adapter.processor.call_args.kwargs["do_rescale"] is True
    # Each image declares the patch slots before its end token.
    metadata = get_multimodal_item_metadata(extra["multimodal_data"])
    assert metadata.item_refs == (("image", 0), ("image", 1))
    assert metadata.output_embedding_lengths == (2, 3)


@pytest.mark.parametrize("count", [1, 2])
def test_gemma3_places_its_in_vocabulary_image_token(count):
    # The serving path mirrors text_config.vocab_size (262208) onto the config,
    # so the image soft token (262144) is inside the vocabulary.
    processor = Gemma3InputProcessor.__new__(Gemma3InputProcessor)
    processor._config = SimpleNamespace(
        image_token_index=262144, mm_tokens_per_image=256, vocab_size=262208
    )
    processor._dtype = torch.float32
    image_ids = [255999] + [262144] * 256 + [256000]

    def hf_processor(text, images, **kwargs):
        return BatchFeature(
            {
                "input_ids": torch.tensor([[2] + image_ids * len(images) + [107]]),
                "pixel_values": torch.zeros(len(images), 3, 4, 4),
            }
        )

    hf_processor.image_processor = SimpleNamespace(do_rescale=True)
    processor._processor = hf_processor
    images = [Image.new("RGB", (4, 4), (index, 0, 0)) for index in range(count)]
    _, extra = create_input_processor_with_hash(processor)(
        {"prompt": "", "multi_modal_data": {"image": images}}, SamplingParams()
    )
    placed = extra["multimodal_input"]
    assert placed.multimodal_positions == [2 + 258 * index for index in range(count)]
    assert placed.multimodal_lengths == [256] * count
    assert len(set(map(tuple, placed.multimodal_hashes))) == count


def test_hyperclovax_preserves_rgba_tensor_pixels():
    image = torch.tensor([1.0, 0.5, 0.0, 1.0]).view(4, 1, 1).expand(4, 8, 8)
    adapter = Mock()
    adapter._preprocess.return_value = (torch.tensor([1]), None)
    adapter._post_process.return_value = torch.tensor([1])

    HCXVisionInputProcessor.call_with_text_prompt(
        adapter, {"multi_modal_data": {"image": [image]}}, None
    )

    converted = adapter._preprocess.call_args.args[1][0]
    assert isinstance(converted, Image.Image)
    assert converted.mode == "RGBA"
    assert converted.getpixel((0, 0)) == (255, 127, 0, 255)


@pytest.mark.parametrize("pad_before_second_image", [False, True])
def test_hyperclovax_rejects_image_slots_the_prompt_drops(pad_before_second_image):
    processor = HCXVisionInputProcessor.__new__(HCXVisionInputProcessor)
    processor._config = SimpleNamespace(img_start_id=5, decoder_max_length=64)
    processor._tokenizer = SimpleNamespace(pad_token_id=0)
    processor.tllm_multimodal_token_id = 99
    ids = [1, 5, 2, 0, 5, 3] if pad_before_second_image else [1, 5, 2, 5, 3]
    preprocessed = {"vision_query_lengths": [[3, 3]], "pixel_values": [[torch.zeros(3, 2, 2)] * 2]}
    processor._preprocess = lambda *args: (torch.tensor([ids]), preprocessed)
    inputs = {"prompt": "", "multi_modal_data": {}}
    if pad_before_second_image:
        with pytest.raises(ValueError, match="fewer image slots than its images need"):
            processor.call_with_text_prompt(inputs, None)
    else:
        fused, _ = processor.call_with_text_prompt(inputs, None)
        assert fused.count(99) == 6


def test_vila_decoded_video_pixels(monkeypatch):
    frames = np.arange(2 * 4 * 8 * 3, dtype=np.uint8).reshape(2, 4, 8, 3)
    frames.setflags(write=False)
    monkeypatch.setattr(
        modeling_vila,
        "process_images",
        lambda frames, *args, **kwargs: (torch.stack(tuple(frames)), None, None),
    )
    video = VideoData(frames=frames, metadata={})
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        pixels, _, counts = modeling_vila.VilaInputProcessor._preprocess(
            Mock(), {"video": [video]}, {}
        )
    finally:
        torch.set_default_dtype(previous_dtype)
    assert pixels.dtype == torch.float32 and counts == [2]
    expected = torch.from_numpy(frames.astype(np.float32) * (1.0 / 255.0)).permute(0, 3, 1, 2)
    torch.testing.assert_close(pixels, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="uint8"):
        modeling_vila.VilaInputProcessor._preprocess(
            Mock(), {"video": [VideoData(frames=frames.astype(np.float32), metadata={})]}, {}
        )


@pytest.mark.parametrize("stacked_clips", [False, True])
def test_vila_declares_the_slots_of_each_item(monkeypatch, stacked_clips):
    processor = modeling_vila.VilaInputProcessor.__new__(modeling_vila.VilaInputProcessor)
    processor._config = SimpleNamespace(hidden_size=4)
    # One media token per image; the frame terminator is one text token.
    processor._tokenizer = Mock(
        media_token_ids={"image": 7},
        side_effect=lambda text, **kwargs: SimpleNamespace(
            input_ids=torch.tensor([[1, 7, 2, 7]]) if kwargs else [9]
        ),
    )
    processor.device = "cpu"
    processor.conv_mode = None
    if stacked_clips:
        # A one-frame clip and a three-frame clip come back as four stacked
        # frames of one slot each. Each clip keeps its own frames.
        modality, lengths = "video", (1, 3)
        processor._preprocess = lambda *args, **kwargs: (None, None, [1, 3])
        processor._process = lambda *args: torch.zeros(4, 1, 4)
        expected = [1, 7, 9, 2, 7, 9, 7, 9, 7, 9]
    else:
        modality, lengths = "image", (2, 3)
        processor._preprocess = lambda *args, **kwargs: (None, None, None)
        processor._process = lambda *args: [torch.zeros(2, 4), torch.zeros(3, 4)]
        expected = [1, 7, 7, 9, 2, 7, 7, 7, 9]
    monkeypatch.setattr(modeling_vila, "_apply_chat_template", lambda text, *args: text)
    ids, extra = processor.call_with_text_prompt(
        {"prompt": "", "multi_modal_data": {modality: [None, None]}}, SamplingParams()
    )
    assert ids == expected
    metadata = get_multimodal_item_metadata(extra["multimodal_data"])
    assert metadata.item_refs == ((modality, 0), (modality, 1))
    assert metadata.output_embedding_lengths == lengths


def test_phi4mm_orders_images_and_clips_by_their_prompt_slots():
    image, audio = _IMAGE_SPECIAL_TOKEN_ID, _AUDIO_SPECIAL_TOKEN_ID
    adapter = Mock(dtype=torch.float32)
    adapter.processor.image_processor.return_value = {"num_img_tokens": torch.tensor([2, 1])}
    adapter.processor.audio_processor.return_value = {"audio_embed_sizes": torch.tensor([3])}
    fields = (
        "input_image_embeds",
        "image_sizes",
        "image_attention_mask",
        "input_audio_embeds",
        "audio_embed_sizes",
        "audio_attention_mask",
        "audio_projection_mode",
    )
    adapter._post_process.return_value = {
        **dict.fromkeys(fields, torch.zeros(1)),
        "input_ids": torch.tensor([[1, image, image, 2, audio, audio, audio, 3, image]]),
    }
    _, extra = Phi4MMInputProcessor.call_with_text_prompt(
        adapter, {"multi_modal_data": {"image": [None, None], "audio": [None]}}, SamplingParams()
    )
    metadata = get_multimodal_item_metadata(extra["multimodal_data"])
    assert metadata.item_refs == (("image", 0), ("audio", 0), ("image", 1))
    assert metadata.output_embedding_lengths == (2, 3, 1)
