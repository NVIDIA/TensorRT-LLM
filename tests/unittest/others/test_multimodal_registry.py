# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import unittest

import numpy as np
import pytest
import torch
from PIL import Image
from utils.llm_data import get_checkpoint

from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY, select_multimodal_fields)
from tensorrt_llm.inputs.registry import (MULTIMODAL_PLACEHOLDER_REGISTRY,
                                          MultimodalPlaceholderMetadata,
                                          MultimodalPlaceholderPlacement,
                                          create_input_processor,
                                          create_input_processor_with_hash)
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.tokenizer.tokenizer import tokenizer_factory

pytestmark = pytest.mark.cpu_only


def _image(width: int, height: int, seed: int) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0,
                                                  256, (height, width, 3),
                                                  dtype=np.uint8)
    return Image.fromarray(pixels)


def _image_identities(checkpoint: str):
    """Return a function that gives each image of a request its digest and payload.

    The payload is the image's part of every processed field, selected by the
    partitions that the processor declares, as raw bytes with dtype and shape.
    """
    path = get_checkpoint(checkpoint)
    processor = create_input_processor(path, tokenizer_factory(path))
    process = create_input_processor_with_hash(processor)
    marker = MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder(
        processor.config.model_type, "image")

    def raw(value):
        if not isinstance(value, torch.Tensor):
            return value
        data = value.contiguous().reshape(-1).view(torch.uint8)
        return str(value.dtype), tuple(value.shape), data.numpy().tobytes()

    def identities(images: list, **request) -> list[tuple[list[int], dict]]:
        _, extra = process(
            {
                "prompt": marker * len(images) + "Describe.",
                "multi_modal_data": {
                    "image": list(images)
                },
                **request
            }, SamplingParams())
        processed = extra["multimodal_data"]
        metadata = processed[MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
        partitions = metadata.input_partitions["image"]
        # Every tensor that the encoder gets for the images has a declared
        # owner, so no field is left out of the comparison.
        assert all(name in partitions
                   for name, value in processed["image"].items()
                   if isinstance(value, torch.Tensor))
        digests = dict(
            zip(metadata.item_refs,
                extra["multimodal_input"].multimodal_hashes))
        return [(tuple(digests["image", index]), {
            name: raw(value)
            for name, value in select_multimodal_fields(
                processed["image"], partitions, [index]).items()
            if name in partitions
        }) for index in range(len(images))]

    identities.processor = processor
    return identities


@pytest.mark.parametrize(
    "checkpoint",
    ["Cosmos3-Edge", "Qwen3.8-Flash-Next-FP8", "gemma/gemma-4-26B-A4B-it"])
def test_images_with_one_digest_have_one_payload(checkpoint):
    identities = _image_identities(checkpoint)
    target, peer = _image(320, 256, 1), _image(640, 384, 2)
    tensor = torch.from_numpy(np.array(_image(96, 64, 3))).permute(2, 0, 1)
    alone = identities([target])[0]
    paired = identities([peer, target])
    tripled = identities([target, peer, target])
    # An image keeps its digest next to images of its own container kind.
    same_kind = (paired[1], tripled[0], tripled[2])
    assert [digest for digest, _ in same_kind] == [alone[0]] * 3
    mixed = identities([tensor, target])
    payloads = {}
    for digest, payload in (alone, *paired, *tripled, *mixed):
        # Every image that got this digest has the same payload, byte for byte.
        assert payloads.setdefault(digest, payload) == payload


def test_cosmos3_edge_image_slots_with_own_resize_bounds_get_own_digests():
    identities = _image_identities("Cosmos3-Edge")
    image = _image(512, 512, 4)
    first, second = identities([image, image])
    assert first == second
    # `per_image_kwargs` gives the same image another grid in another slot.
    bounds = [{"max_pixels": 65536}, {"max_pixels": 262144}]
    small, large = identities([image, image],
                              mm_processor_kwargs={"per_image_kwargs": bounds})
    assert small[1]["image_grid_thw"] != large[1]["image_grid_thw"]
    assert small[0] != large[0]
    # A bound of 0 or None selects the processor default, in any slot.
    unset = [{"max_pixels": 0}, {"max_pixels": None}]
    first, second = identities([image, image],
                               mm_processor_kwargs={"per_image_kwargs": unset})
    assert first == second
    # Bounds configured on the image processor apply to a request without them.
    identities.processor.processor.image_processor.per_image_kwargs = bounds
    small, large = identities([image, image])
    assert small[1]["image_grid_thw"] != large[1]["image_grid_thw"]
    assert small[0] != large[0]


class TestMultimodalPlaceholderRegistry(unittest.TestCase):

    def setUp(self):
        self.model_type = "test_model_type"
        self.placeholder_metadata = MultimodalPlaceholderMetadata(
            placeholder_map={
                "image": "IMAGE_PLACEHOLDER",
                "video": "VIDEO_PLACEHOLDER"
            },
            placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
            placeholders_separator="\n")

    def test_new_registration(self):
        MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
            self.model_type, self.placeholder_metadata)
        self.assertEqual(
            MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder_metadata(
                self.model_type), self.placeholder_metadata)
        MULTIMODAL_PLACEHOLDER_REGISTRY.remove_placeholder_metadata(
            self.model_type)

    def test_registered_model_types(self):
        pre_reg_model_types = list(
            MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_model_types())

        # register the model type
        MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
            self.model_type, self.placeholder_metadata)

        post_reg_model_types = list(
            MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_model_types())
        self.assertEqual(
            len(pre_reg_model_types) + 1, len(post_reg_model_types))
        self.assertIn(self.model_type, post_reg_model_types)

        MULTIMODAL_PLACEHOLDER_REGISTRY.remove_placeholder_metadata(
            self.model_type)

    def test_validity(self):
        MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
            self.model_type, self.placeholder_metadata)
        self.assertTrue(
            MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid(self.model_type, "image"))
        self.assertTrue(
            MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid(self.model_type, "video"))
        self.assertFalse(
            MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid(self.model_type, "audio"))

        MULTIMODAL_PLACEHOLDER_REGISTRY.remove_placeholder_metadata(
            self.model_type)

    def test_model_types_per_modality(self):
        pre_reg_image_model_types = list(
            MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_image_model_types())
        pre_reg_video_model_types = list(
            MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_video_model_types())
        pre_reg_audio_model_types = list(
            MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_audio_model_types())

        # register the model type for image and video
        MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
            self.model_type, self.placeholder_metadata)

        post_reg_image_model_types = list(
            MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_image_model_types())
        post_reg_video_model_types = list(
            MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_video_model_types())
        post_reg_audio_model_types = list(
            MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_audio_model_types())
        self.assertEqual(
            len(pre_reg_image_model_types) + 1, len(post_reg_image_model_types))
        self.assertEqual(
            len(pre_reg_video_model_types) + 1, len(post_reg_video_model_types))
        self.assertEqual(len(pre_reg_audio_model_types),
                         len(post_reg_audio_model_types))
        self.assertIn(self.model_type, post_reg_image_model_types)
        self.assertIn(self.model_type, post_reg_video_model_types)
        self.assertNotIn(self.model_type, post_reg_audio_model_types)

        MULTIMODAL_PLACEHOLDER_REGISTRY.remove_placeholder_metadata(
            self.model_type)


if __name__ == "__main__":
    unittest.main()
