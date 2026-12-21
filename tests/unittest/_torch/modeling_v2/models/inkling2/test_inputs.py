# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of Inkling 2's input processor (`inkling2/inputs.py`): its registration, the tiles it
cuts an image into, and the placeholders it expands."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

import tensorrt_llm._torch.model_config as model_config_mod
from tensorrt_llm._torch.configs import Inkling2Config
from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_input_processor
from tensorrt_llm._torch.modeling_v2.models.inkling2 import inputs
from tensorrt_llm.inputs.content_format import ContentFormat
from tensorrt_llm.inputs.data import TextPrompt, TokensPrompt
from tensorrt_llm.inputs.registry import (
    MULTIMODAL_PLACEHOLDER_REGISTRY,
    create_input_processor,
    create_input_processor_with_hash,
)
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only

IMAGE_ID = 200054
#: Normalized values: a white pixel, a black one, and the padding (-1 on the 0-255 scale).
WHITE, BLACK, PAD = 1.0, -1.0, float(torch.tensor(-128.5 / 127.5).to(torch.bfloat16))


class _Tokenizer:
    """Each character is its code point; the image placeholder is one token."""

    def convert_tokens_to_ids(self, token):
        return IMAGE_ID if token == inputs.IMAGE_PLACEHOLDER else None

    def encode(self, text, add_special_tokens=True, truncation=False, max_length=None):
        ids = []
        for i, part in enumerate(text.split(inputs.IMAGE_PLACEHOLDER)):
            if i:
                ids.append(IMAGE_ID)
            ids += [ord(c) for c in part]
        return ids[:max_length] if truncation else ids


@pytest.fixture
def processor():
    return inputs.Inkling2InputProcessor("/ckpt", Inkling2Config(), _Tokenizer())


def _image(height, width, value=255):
    return Image.fromarray(np.full((height, width, 3), value, dtype=np.uint8))


def test_the_family_declares_its_processor_and_placeholders():
    """The family's `@input_processor_for` returns the processor and registers its placeholders
    under model_type `inkling2`."""
    config = Inkling2Config(architectures=[inputs.ARCHITECTURE])
    assert modeling_v2_input_processor(config) is inputs.Inkling2InputProcessor
    assert inputs.Inkling2InputProcessor._registered_model_type == inputs.MODEL_TYPE
    assert MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid("inkling2", "image")
    placeholder = MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder("inkling2", "image")
    assert placeholder == "<|unused_200054|>"
    assert MULTIMODAL_PLACEHOLDER_REGISTRY.get_content_format("inkling2") is ContentFormat.OPENAI


def test_create_input_processor_finds_it_by_architecture(monkeypatch):
    """No model class of the zoo implements the architecture: the lookup takes the processor
    the family declares for it."""
    config = Inkling2Config(architectures=[inputs.ARCHITECTURE])
    monkeypatch.setattr(
        model_config_mod.ModelConfig,
        "from_pretrained",
        classmethod(lambda _cls, *a, **k: SimpleNamespace(pretrained_config=config)),
    )
    monkeypatch.setattr(model_config_mod, "hf_remote_code_lock", nullcontext)
    processor = create_input_processor("/ckpt", _Tokenizer())
    assert type(processor) is inputs.Inkling2InputProcessor


def test_a_processor_without_a_tokenizer_takes_token_ids_only(tmp_path):
    """`skip_tokenizer_init` and every engine worker pass no tokenizer. The processor then loads
    none: it starts on a checkpoint directory without tokenizer files, expands a prompt of token
    ids, and refuses a text prompt."""
    processor = inputs.Inkling2InputProcessor(str(tmp_path), Inkling2Config(), None)
    assert processor.tokenizer is None
    request = TokensPrompt(
        prompt_token_ids=[5, IMAGE_ID, 6], multi_modal_data={"image": [_image(40, 80)]}
    )
    ids, extra = processor(request, SamplingParams())
    assert ids == [5, IMAGE_ID, IMAGE_ID, 6]
    assert extra["multimodal_data"]["image"]["pixel_values"].shape == (2, 40, 40, 3)
    with pytest.raises(ValueError, match="tokenizer is required"):
        processor(TextPrompt(prompt="hi"), SamplingParams())


@pytest.mark.parametrize(
    "size, grid", [((40, 40), (1, 1)), ((41, 40), (2, 1)), ((1080, 1920), (27, 48))]
)
def test_an_image_is_cut_into_whole_tiles_without_resizing(size, grid):
    assert inputs.image_grid(*size) == grid


def test_tiles_are_row_major_with_channels_last_and_padded(processor):
    rgb = torch.zeros(3, 70, 110, dtype=torch.uint8)
    rgb[:, 45, 85] = torch.tensor([255, 0, 255], dtype=torch.uint8)
    tiles = inputs.image_tiles(rgb)
    assert tiles.shape == (6, 40, 40, 3) and tiles.dtype == torch.bfloat16
    # Pixel (45, 85) is in tile row 1, column 2 (tile 5), at (5, 5) inside it.
    assert tiles[5, 5, 5].tolist() == [WHITE, BLACK, WHITE]
    assert tiles[5, 29, 29].tolist() == [BLACK] * 3  # pixel (69, 109): the image's last
    assert tiles[5, 30, 0].tolist() == [PAD] * 3  # row 70: padding
    assert tiles[5, 0, 30].tolist() == [PAD] * 3  # column 110: padding
    assert tiles[0, 39, 39].tolist() == [BLACK] * 3


def test_values_are_normalized_as_the_reference():
    rgb = torch.arange(256, dtype=torch.uint8).repeat(3, 1).reshape(3, 1, 256)
    values = inputs.image_tiles(rgb).float()[:, 0, :, 0].reshape(-1)[:256]
    expected = ((torch.arange(256).float() - 127.5) / 127.5).to(torch.bfloat16).float()
    assert torch.equal(values, expected)


def test_a_transparent_image_lies_on_the_checkerboard():
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba[..., :3] = 10
    rgba[0, 0, 3] = 255  # opaque
    rgba[0, 1, 3] = 128  # half
    rgb = inputs.to_rgb(Image.fromarray(rgba, mode="RGBA"))
    assert rgb[:, 0, 0].tolist() == [10] * 3
    assert rgb[:, 0, 1].tolist() == [(10 * 128 + 204 * 127 + 127) // 255] * 3
    assert rgb[:, 0, 2].tolist() == [204] * 3  # transparent: the light square
    assert rgb[:, 0, 8].tolist() == [153] * 3  # the next square is dark
    assert rgb[:, 8, 8].tolist() == [204] * 3


@pytest.mark.parametrize("kind", ["gray_pil", "float_tensor", "uint8_array"])
def test_other_image_forms_give_the_same_pixels(kind):
    pixels = np.random.default_rng(0).integers(0, 256, (5, 7), dtype=np.uint8)
    expected = torch.from_numpy(pixels).expand(3, -1, -1)
    image = {
        "gray_pil": Image.fromarray(pixels, mode="L"),
        "float_tensor": torch.from_numpy(pixels).float().div(255).expand(3, -1, -1),
        "uint8_array": np.repeat(pixels[..., None], 3, axis=2),
    }[kind]
    assert torch.equal(inputs.to_rgb(image), expected)


@pytest.mark.parametrize("shape", [(3, 40, 3), (1, 7, 1), (4, 5, 3)])
def test_uint8_pixels_that_are_an_image_in_both_layouts_are_refused(shape):
    """The framework hashes a uint8 array and a uint8 tensor of one shape and content to the
    same key. `to_rgb` reads the array as `[H, W, C]` and the tensor as `[C, H, W]`, so it takes
    neither when the shape is an image both ways. A float tensor has no such array."""
    pixels = np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)
    for image in (pixels, torch.from_numpy(pixels)):
        with pytest.raises(ValueError, match="send this image as a PIL image"):
            inputs.to_rgb(image)
    taken = inputs.to_rgb(torch.from_numpy(pixels).float().div(255))
    assert taken.shape == (3, shape[1], shape[2])


def test_each_placeholder_becomes_one_per_tile(processor):
    prompt = f"a{inputs.IMAGE_PLACEHOLDER}b{inputs.IMAGE_PLACEHOLDER}c"
    images = [_image(70, 110), _image(40, 40, value=0)]
    ids, extra = processor(
        TextPrompt(prompt=prompt, multi_modal_data={"image": images}), SamplingParams()
    )
    assert ids == [97] + [IMAGE_ID] * 6 + [98] + [IMAGE_ID] + [99]
    data = extra["multimodal_data"]["image"]
    assert data["pixel_values"].shape == (7, 40, 40, 3)
    assert data["image_grid_thw"].tolist() == [[1, 2, 3], [1, 1, 1]]
    assert data["pixel_values"][6].eq(BLACK).all()


def test_token_ids_are_expanded_without_retokenizing(processor):
    request = TokensPrompt(
        prompt_token_ids=[5, IMAGE_ID, 6], multi_modal_data={"image": [_image(40, 80)]}
    )
    ids, extra = processor(request, SamplingParams())
    assert ids == [5, IMAGE_ID, IMAGE_ID, 6]
    assert extra["multimodal_data"]["image"]["image_grid_thw"].tolist() == [[1, 1, 2]]


def test_a_text_prompt_passes_through(processor):
    assert processor(TextPrompt(prompt="hi"), SamplingParams()) == ([104, 105], None)


def test_a_text_prompt_is_truncated_as_the_request_asks(processor):
    params = SamplingParams(truncate_prompt_tokens=2)
    assert processor(TextPrompt(prompt="hello"), params) == ([104, 101], None)


def test_tokens_per_image(processor):
    assert processor.get_num_tokens_per_image(image=_image(1080, 1920)) == 27 * 48
    assert processor.get_num_tokens_per_image(image=torch.zeros(3, 41, 39)) == 2


_IMG, _ONE = inputs.IMAGE_PLACEHOLDER, {"image": [_image(8, 8)]}
_SIDE = inputs.MAX_IMAGE_SIDE


@pytest.mark.parametrize(
    "prompt, mm_data, kwargs, error",
    [
        (_IMG, {"image": [_image(8, 8), _image(8, 8)]}, None, "1 image placeholders"),
        ("x", _ONE, None, "0 image placeholders"),
        (_IMG, {}, None, "carries no image"),
        ("x", {"video": [_image(8, 8)]}, None, "images only"),
        (_IMG, _ONE, {"max_pixels": 1}, "no image processor"),
        (_IMG, {"image": [torch.zeros(3, 0, 8, dtype=torch.uint8)]}, None, "at least one pixel"),
        (_IMG, {"image": [_image(8, _SIDE + 1)]}, None, f"image 0 is {_SIDE + 1}x8 pixels"),
        (_IMG * 2, {"image": [_image(8, 8), _image(_SIDE + 1, 8)]}, None, "at most 4096 pixels"),
    ],
    ids=[
        "too_many_images",
        "no_placeholder",
        "no_image",
        "video",
        "processor_kwargs",
        "no_pixel",
        "too_wide",
        "too_tall",
    ],
)
def test_requests_it_refuses(processor, prompt, mm_data, kwargs, error):
    request = TextPrompt(prompt=prompt, multi_modal_data=mm_data, mm_processor_kwargs=kwargs)
    with pytest.raises(ValueError, match=error):
        processor(request, SamplingParams())


def test_an_image_of_the_largest_side_is_taken(processor: inputs.Inkling2InputProcessor) -> None:
    request = TextPrompt(prompt=_IMG, multi_modal_data={"image": [_image(_SIDE, 8)]})
    ids, extra = processor(request, SamplingParams())
    assert extra["multimodal_data"]["image"]["image_grid_thw"].tolist() == [[1, 103, 1]]
    assert ids == [IMAGE_ID] * 103


@pytest.mark.parametrize(
    "image",
    [
        _image(8, _SIDE + 1),
        np.zeros((8, _SIDE + 1, 3), dtype=np.uint8),
        torch.zeros(3, 8, _SIDE + 1),
    ],
    ids=["pil", "array", "tensor"],
)
def test_an_image_over_the_limit_is_refused_before_its_conversion(
    processor: inputs.Inkling2InputProcessor, monkeypatch: pytest.MonkeyPatch, image: Any
) -> None:
    """Each form holds its height and width at other places."""

    def to_rgb(image: Any) -> torch.Tensor:
        raise AssertionError("the processor converted an image over the limit")

    monkeypatch.setattr(inputs, "to_rgb", to_rgb)
    request = TextPrompt(prompt=_IMG, multi_modal_data={"image": [image]})
    with pytest.raises(ValueError, match=f"image 0 is {_SIDE + 1}x8 pixels"):
        processor(request, SamplingParams())


def test_a_tuple_of_images_is_one_item_as_the_hashing_reads_it(processor):
    """The framework's hashing takes a value that is not a list as one image. A processor that
    took a tuple as several would answer a request whose hashing fails, and hashing would then
    stay off for the process."""
    request = TextPrompt(prompt=_IMG, multi_modal_data={"image": (_image(8, 8),)})
    with pytest.raises(TypeError, match="a PIL image, a tensor or an array"):
        processor(request, SamplingParams())


def test_a_request_that_cannot_be_hashed_fails_and_hashing_stays_on(processor):
    """The processor declares that it supports hashing. The framework then refuses a request it
    cannot hash; it does not serve the request without hashes and turn hashing off for the
    process. Without hashes, block reuse would key an image's tokens by the placeholder id alone,
    which every image of the same tile grid shares."""
    assert processor.multimodal_hashing_supported is True
    wrapped = create_input_processor_with_hash(processor)
    unhashable = TextPrompt(
        prompt=_IMG, multi_modal_data=dict(_ONE), multi_modal_uuids={"image": ["a", "b"]}
    )
    with pytest.raises(ValueError, match="UUID list length"):
        wrapped(unhashable, SamplingParams())
    assert processor.multimodal_hashing_supported is True

    ids, extra = wrapped(TextPrompt(prompt=_IMG, multi_modal_data=dict(_ONE)), SamplingParams())
    assert ids == [IMAGE_ID]
    hashed = extra["multimodal_input"]
    assert len(hashed.multimodal_hashes) == 1 and hashed.multimodal_positions == [0]


def test_a_config_with_other_tiles_is_refused():
    config = Inkling2Config(vision_config=dict(native_patch_size=14))
    with pytest.raises(ValueError, match="28-pixel tiles"):
        inputs.Inkling2InputProcessor("/ckpt", config, _Tokenizer())
