# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check image masks, tower inputs, decoder arguments and request admission on CPU."""

import re
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from _torch.modeling_v2.test_modeling_v2_multimodal import IMAGE_TOKEN, _TinyLlm
from PIL import Image
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.vision import encoder
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.vision.image_model import (
    DeepseekV41ImageModel,
    DeepseekV41ImageTower,
    image_rows_mask,
    refuse_image_request,
    refuse_image_step,
)
from tensorrt_llm._torch.models.deepseek_v41_processor import (
    DeepseekV41InputProcessor,
    image_item_record,
)
from tensorrt_llm._torch.models.modeling_multimodal_mixin import PreparedLlmInputs
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm.inputs import create_input_processor_with_hash
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalParams,
    MultimodalRuntimeData,
)
from tensorrt_llm.llmapi.llm_args import MultimodalConfig

pytestmark = pytest.mark.cpu_only

_IMG = 129264


def test_mask_from_the_executor_indices_and_from_the_ids():
    ids = torch.tensor([5, _IMG, _IMG, _IMG, _IMG, 9, 7])
    by_index = image_rows_mask(ids, torch.tensor([1, 2, 3, 4]), _IMG, "cpu")
    by_id = image_rows_mask(ids, None, _IMG, "cpu")
    assert by_index.tolist() == by_id.tolist() == [False, True, True, True, True, False, False]
    assert not image_rows_mask(ids, torch.tensor([], dtype=torch.long), _IMG, "cpu").any()


def _bare_model() -> DeepseekV41ImageModel:
    model = DeepseekV41ImageModel.__new__(DeepseekV41ImageModel)
    torch.nn.Module.__init__(model)
    model.image_token_id = _IMG
    return model


def test_text_target_gets_raw_ids_embeddings_and_mask() -> None:
    ids = torch.tensor([5, _IMG, _IMG, _IMG, _IMG, 9])
    embeds = torch.randn(6, 8)
    kwargs = _bare_model().get_language_model_forward_kwargs(
        attn_metadata="md",
        input_ids=None,
        raw_input_ids=ids,
        position_ids="pos",
        inputs_embeds=embeds,
        mm_inputs=PreparedLlmInputs(None, embeds),
        return_context_logits=False,
        spec_metadata="spec",
        resource_manager="rm",
        context_requests=["r"],
        mm_token_indices=torch.tensor([1, 2, 3, 4]),
        text_token_indices=torch.tensor([0, 5]),
        num_generation_requests=0,
        multimodal_params=[],
    )
    # The shared base hands over the embeddings without ids; the raw ids travel as `orig_input_ids`.
    assert kwargs["input_ids"] is None and kwargs["orig_input_ids"] is ids
    assert kwargs["inputs_embeds"] is embeds
    assert kwargs["image_mask"].tolist() == [False, True, True, True, True, False]
    assert (
        kwargs["spec_metadata"] == "spec"
        and kwargs["resource_manager"] == "rm"
        and kwargs["context_requests"] == ["r"]
    )
    assert not {"num_generation_requests", "multimodal_params"} & set(kwargs)


def test_text_step_has_no_mask() -> None:
    ids = torch.tensor([5, 6])
    kwargs = _bare_model().get_language_model_forward_kwargs(
        attn_metadata="md",
        input_ids=ids,
        raw_input_ids=ids,
        position_ids="pos",
        inputs_embeds=None,
        mm_inputs=PreparedLlmInputs(ids, None),
        return_context_logits=False,
    )
    assert kwargs["input_ids"] is ids and kwargs["inputs_embeds"] is None
    assert "image_mask" not in kwargs
    assert kwargs.get("orig_input_ids") is None or kwargs["orig_input_ids"] is ids


def test_tower_encodes_request_after_request_image_after_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One vision pass preserves each image's attention, grid and position in the output."""
    vision = dict(
        num_hidden_layers=2,
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=32,
        patch_size=2,
        downsample_ratio=2,
        rope_theta=10000.0,
    )
    tower = DeepseekV41ImageTower(vision, torch.float32, text_hidden=8)
    gen = torch.Generator().manual_seed(1234)
    for weight in tower.encoder.w.values():
        weight.normal_(std=0.25, generator=gen)
    expected = []

    def request(*grids: tuple[int, int]) -> MultimodalParams:
        images = []
        for h, w in grids:
            pixels = torch.randn(h * w, 3, 2, 2, generator=gen)
            if h < w:
                pixels = pixels.flatten(1)
            r, c = -(-h // 2), -(-w // 2)
            length = r * (c + 1) + 2
            images.append((pixels, (h, w), (r, c), length))
            expected.append(tower.encoder(pixels, h, w, r, c, length))
        fields = ("pixel_values", "image_grid_hw", "llm_grid_hw", "num_tokens")
        image = dict(zip(fields, map(list, zip(*images))))
        return MultimodalParams(multimodal_data={"image": image})

    first = request((2, 4), (3, 3))
    second = request((2, 4), (4, 2))
    attention = Mock(wraps=encoder.vision_attention)
    monkeypatch.setattr(encoder, "vision_attention", attention)
    spans = tower(**tower.build_batched_input([first, second]))
    assert [call.args[0].shape[0] for call in attention.call_args_list] == [33, 33]
    torch.testing.assert_close(spans, torch.cat(expected))
    first.multimodal_data["image"]["num_tokens"].pop()
    with pytest.raises(ValueError, match="image 1: num_tokens length is 1, expected 2"):
        tower.build_batched_input([first])


@pytest.mark.parametrize(
    "count, fields, record, message",
    [
        (0, {}, {}, None),  # text
        (1, {}, {}, None),
        (1, {"pixel_values": [torch.empty(4, 3, 2, 2)]}, {}, None),
        (2, {}, {}, None),
        (1, {"num_tokens": [4, 4]}, {}, "image 1: num_tokens length is 2, expected 1"),
        (2, {"positions": [0]}, {}, "image 1: positions length is 1, expected 2"),
        (1, {"token_types": {}}, {}, "image 0: token_types is dict, expected a list or tuple"),
        (
            1,
            {"pixel_values": [torch.empty(3, 12)]},
            {},
            "image 0: pixel_values has shape (3, 12), expected 4 patches for image_grid_hw 2x2",
        ),
        (
            1,
            {"pixel_values": [torch.empty(4, 3)]},
            {},
            "image 0: pixel_values has 3 values per patch, expected 12",
        ),
        (1, {"llm_grid_hw": [(2, 1)]}, {}, "image 0: llm_grid_hw is (2, 1), expected (1, 1)"),
        # The merged area and span agree, but the line breaks fall on the wrong axis.
        (
            1,
            {
                "image_grid_hw": [(2, 4)],
                "llm_grid_hw": [(2, 1)],
                "num_tokens": [6],
                "pixel_values": [torch.empty(8, 12)],
            },
            {},
            "image 0: llm_grid_hw is (2, 1), expected (1, 2)",
        ),
        (1, {"num_tokens": [5]}, {}, "image 0: num_tokens is 5, expected 4"),
        (
            1,
            {},
            {"output_embedding_lengths": [5]},
            "image 0: output_embedding_lengths is 5, expected 4",
        ),
        (
            1,
            {},
            {"item_refs": [("image", 0), ("image", 1)]},
            "image 1: item_refs is ('image', 1), expected None",
        ),
        (
            1,
            {},
            {"item_refs": [("video", 0)]},
            "image 0: item_refs is ('video', 0), expected ('image', 0)",
        ),
        (
            2,
            {},
            {"item_refs": [("image", 1), ("image", 0)]},
            "image 0: item_refs is ('image', 1), expected ('image', 0)",
        ),
        (2, {}, {"input_partitions": {}}, "images 0 to 1: input_partitions is {}, expected"),
        (
            2,
            {},
            {"encoder_token_lengths": [4, 1]},
            "image 1: encoder_token_lengths is 1, expected 4",
        ),
        (
            2,
            {},
            {"encoder_token_lengths": None},
            "image 0: encoder_token_lengths is None, expected 4",
        ),
    ],
)
def test_tower_checks_image_payload_at_admission(
    count: int, fields: dict[str, Any], record: dict[str, Any], message: str | None
) -> None:
    tower = DeepseekV41ImageTower.__new__(DeepseekV41ImageTower)
    torch.nn.Module.__init__(tower)
    weights = {"vision.patch_embed.proj.weight": torch.empty(0, 12)}
    tower.encoder = SimpleNamespace(ratio=2, w=weights)
    data = None
    if count:
        image = {
            "pixel_values": [torch.empty(4, 12)] * count,
            "image_grid_hw": [(2, 2)] * count,
            "llm_grid_hw": [(1, 1)] * count,
            "token_types": [torch.zeros(1)] * count,
            "num_tokens": [4] * count,
            "positions": list(range(count)),
        }
        metadata = replace(image_item_record(image), **record)
        image.update(fields)
        data = {"image": image, MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata}
    with pytest.raises(ValueError, match=re.escape(message)) if message else nullcontext():
        tower.validate_request(_request(data))


class _TextTarget(_TinyLlm):
    def __init__(self, model_config: ModelConfig) -> None:
        # `_TinyLlm` adopts the nested text config, as the family's text targets do.
        super().__init__(model_config)
        self.model.serve_images = Mock()


def _image_config(image_token_id: int, text_hidden: int, **limits: int) -> PretrainedConfig:
    vision = dict(
        num_hidden_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        intermediate_size=4,
        rope_theta=10000.0,
        **limits,
    )
    text = dict(hidden_size=text_hidden, torch_dtype=torch.float32, vocab_size=8)
    return PretrainedConfig.from_dict(
        {
            "text_config": PretrainedConfig.from_dict(text),
            "vision_config": PretrainedConfig.from_dict(vision),
            "image_token_id": image_token_id,
        }
    )


def test_image_model_enables_the_decoder_and_keeps_the_image_token() -> None:
    class Images(DeepseekV41ImageModel):
        llm_class = _TextTarget

    config = _image_config(_IMG, text_hidden=6, patch_size=2, downsample_ratio=2)
    model = Images(ModelConfig(pretrained_config=config, modeling_v2_target=Images))
    assert model.model_config.pretrained_config is config.text_config
    # the projector's width is the text model's
    tower = model.mm_encoders["vision"]
    assert isinstance(tower, DeepseekV41ImageTower) and tower.encoder.text_hidden == 6
    model.llm.model.serve_images.assert_called_once_with()
    assert model.multimodal_token_ids.tolist() == [_IMG]


def _request(data, generation_only=False):
    return SimpleNamespace(py_multimodal_data=data, is_generation_only_request=generation_only)


def test_text_targets_refuse_image_input_without_the_encoder():
    image = {"image": {"pixel_values": [torch.zeros(1)]}}
    with pytest.raises(ValueError, match="disable_mm_encoder"):
        refuse_image_request(_request(image), serves_images=False)
    with pytest.raises(ValueError, match="disable_mm_encoder"):
        refuse_image_request(
            _request({"multimodal_embedding": torch.zeros(4, 8)}), serves_images=False
        )
    refuse_image_request(_request(image), serves_images=True)
    refuse_image_request(
        _request(image, generation_only=True), serves_images=False
    )  # its prompt ran elsewhere
    refuse_image_request(_request(None), serves_images=False)
    refuse_image_request(_request({}), serves_images=False)
    step = [MultimodalParams(multimodal_data=image)]
    with pytest.raises(ValueError, match="disable_mm_encoder"):
        refuse_image_step(step, serves_images=False)
    refuse_image_step(step, serves_images=True)
    refuse_image_step([], serves_images=False)
    refuse_image_step([MultimodalParams()], serves_images=False)


# (gray level, pixel size) of three images: 4, 8 and 8 patches
_X, _Y, _Z = (0, (4, 4)), (255, (8, 4)), (127, (8, 4))


def _image_model_and_processor() -> tuple[DeepseekV41ImageModel, DeepseekV41InputProcessor]:
    class Images(DeepseekV41ImageModel):
        llm_class = _TextTarget

    config = _image_config(
        IMAGE_TOKEN, text_hidden=1, patch_size=2, downsample_ratio=2, min_pixels=0
    )
    tokenizer = Mock(unk_token_id=None, all_special_tokens=[], all_special_ids=[])
    tokenizer.convert_tokens_to_ids.return_value = IMAGE_TOKEN
    processor = DeepseekV41InputProcessor("unused", config, tokenizer)
    model = Images(
        ModelConfig(
            pretrained_config=config,
            modeling_v2_target=Images,
            multimodal_config=MultimodalConfig(encoder_cache_max_bytes=4096),
        )
    )
    return model, processor


def test_composite_validates_processor_images_and_dummy() -> None:
    model, processor = _image_model_and_processor()
    ids, extra = processor(
        {
            "prompt_token_ids": [IMAGE_TOKEN],
            "multi_modal_data": {"image": [Image.new("RGB", (4, 4))]},
        },
        None,
    )
    request = LlmRequest(
        request_id=1,
        max_new_tokens=1,
        input_tokens=ids,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        py_multimodal_data=extra["multimodal_data"],
    )
    model.validate_request(request)
    dummy = processor.get_dummy_mm_data(max_num_encoder_tokens=16, mm_counts={"image": 1})
    request.py_multimodal_data = dummy
    model.validate_request(request)
    dummy["image"]["num_tokens"][0] += 1
    with pytest.raises(ValueError, match="image 0: num_tokens"):
        model.validate_request(request)


_Request = tuple[torch.Tensor, MultimodalParams]


def _recording_image_model(
    budget: int | None = None,
) -> tuple[
    DeepseekV41ImageModel, list[list[int]], Callable[..., _Request], Callable[..., list[float]]
]:
    """Record the gray levels in each tower call and return the fused values at image positions."""
    model, raw_processor = _image_model_and_processor()
    processor = create_input_processor_with_hash(raw_processor, encoder_cache_enabled=True)
    if budget is not None:
        model.model_config.extra_attrs["encoder_max_num_tokens"] = budget
    tower, calls = model.mm_encoders["vision"], []

    def encode_one(
        pixels: torch.Tensor, n_h: int, n_w: int, rows: int, columns: int, length: int
    ) -> torch.Tensor:
        calls[-1].append(round(float(pixels.flatten()[0])))
        return torch.full((length, 1), float(calls[-1][-1]))

    del tower.encoder
    tower.encoder = Mock(
        side_effect=encode_one,
        dtype=torch.float32,
        w={"image_start": torch.zeros(1)},
        forward_batch=lambda images: torch.cat([encode_one(*image) for image in images]),
    )
    tower.register_forward_pre_hook(lambda *_: calls.append([]))

    def request(*images: tuple[int, tuple[int, int]]) -> _Request:
        ids, extra = processor(
            {
                "prompt_token_ids": [1] + [IMAGE_TOKEN, 2] * len(images),
                "multi_modal_data": {
                    "image": [Image.new("L", size, gray) for gray, size in images]
                },
            },
            None,
        )
        data = extra["multimodal_data"]
        return torch.tensor(ids), MultimodalParams(
            multimodal_data=data,
            multimodal_input=extra["multimodal_input"],
            multimodal_runtime=MultimodalRuntimeData(
                0, len(ids), data["multimodal_embed_mask_cumsum"]
            ),
        )

    def step(*requests: _Request) -> list[float]:
        ids = torch.cat([ids for ids, _ in requests])
        mask = ids == IMAGE_TOKEN
        fused = model(
            SimpleNamespace(num_contexts=len(requests), num_generations=0),
            ids,
            multimodal_params=[params for _, params in requests],
            mm_token_indices=mask.nonzero().flatten(),
            text_token_indices=(~mask).nonzero().flatten(),
        )["inputs_embeds"]
        return fused[mask, 0].tolist()

    return model, calls, request, step


def test_tower_calls_are_bounded_by_the_encoder_budget() -> None:
    """Requests can share a call. Split oversized requests by image and preserve prompt order."""
    _, calls, request, step = _recording_image_model(budget=12)
    assert step(request(_X), request(_Y)) == [-1.0] * 4 + [1.0] * 5
    assert calls == [[-1, 1]]
    calls.clear()
    assert step(request(_Y, _X, _Z), request(_X)) == [1.0] * 5 + [-1.0] * 4 + [0.0] * 5 + [-1.0] * 4
    assert calls == [[1, -1], [0, -1]]


def test_second_turn_encodes_only_the_new_image() -> None:
    """Encode only new images on the next turn and restore all embeddings in prompt order."""
    model, calls, request, step = _recording_image_model()
    assert model.encoder_cache_active
    model._initialize_multimodal_encoder_cache(4096)
    assert step(request(_X)) == [-1.0] * 4
    assert step(request(_X, _Y)) == [-1.0] * 4 + [1.0] * 5
    assert calls == [[-1], [1]]
    assert step(request(_Y, _X)) == [1.0] * 5 + [-1.0] * 4  # both cached, in the other order
    assert calls == [[-1], [1]]


def test_item_scheduling_bounds_the_output_of_a_whole_tower_call() -> None:
    assert DeepseekV41ImageModel.supports_mm_encoder_item_scheduling
    tokenizer = Mock(unk_token_id=None, all_special_tokens=[], all_special_ids=[])
    tokenizer.convert_tokens_to_ids.return_value = _IMG
    config = _image_config(_IMG, text_hidden=6)
    processor = DeepseekV41InputProcessor("unused", config, tokenizer)
    # Six images one patch wide each reach the span limit in the same call.
    budget = processor.get_mm_max_tokens_per_item()["image"]
    height, width, ph, pw = processor._plan_grid(14, 1531 * 14)
    patches = (ph // 14) * (pw // 14)
    assert 6 * patches <= budget
    assert height * (width + 1) + 2 == 1024
    assert processor.get_max_mm_encoder_output_embeddings(budget) == 6 * 1024
    assert processor.get_max_mm_encoder_output_embeddings(6 * patches - 1) == 6 * 1024 - 2

    # The token cap can shrink images below the minimum pixel area.
    config.vision_config.min_pixels = 10**6
    processor = DeepseekV41InputProcessor("unused", config, tokenizer)
    height, width, ph, pw = processor._plan_grid(1, 10**6)
    patches = (ph // 14) * (pw // 14)
    assert height * (width + 1) + 2 == 1024
    assert processor.get_max_mm_encoder_output_embeddings(2 * patches) >= 2 * 1024

    config.vision_config.min_pixels = 0
    processor = DeepseekV41InputProcessor("unused", config, tokenizer)
    assert processor.get_max_mm_encoder_output_embeddings(2) == 8  # Two one-patch images.


@pytest.mark.parametrize(
    "limits, largest",
    [
        (dict(patch_size=14, downsample_ratio=3, max_image_tokens=1024), 9189),
        (dict(patch_size=14, downsample_ratio=3), 9189),
        (dict(patch_size=2, downsample_ratio=2, max_image_tokens=40), 148),
    ],
    ids=["released", "default-limit", "small"],
)
def test_tower_declares_the_largest_image_the_processor_plans(
    limits: dict[str, int], largest: int
) -> None:
    """The KV profiler must account for the widest image the processor can plan."""
    tokenizer = Mock(unk_token_id=None, all_special_tokens=[], all_special_ids=[])
    tokenizer.convert_tokens_to_ids.return_value = _IMG
    config = _image_config(_IMG, text_hidden=6, **limits)
    processor = DeepseekV41InputProcessor("unused", config, tokenizer)
    tower = DeepseekV41ImageTower(config.vision_config, torch.float32, text_hidden=6)
    assert tower.max_call_tokens == processor.get_mm_max_tokens_per_item()["image"] == largest
    _, _, height, width = processor._plan_grid(10**6, 1)
    patch = limits["patch_size"]
    assert (height // patch) * (width // patch) == largest
