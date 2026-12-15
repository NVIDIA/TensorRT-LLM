# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check image masks, tower inputs, decoder arguments and request admission on CPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _torch.modeling_v2.test_modeling_v2_multimodal import _TinyLlm
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.vision.image_model import (
    DeepseekV41ImageModel,
    DeepseekV41ImageTower,
    image_rows_mask,
    refuse_image_request,
    refuse_image_step,
)
from tensorrt_llm._torch.models.modeling_multimodal_mixin import PreparedLlmInputs
from tensorrt_llm.inputs.multimodal import MultimodalParams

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


def test_tower_encodes_request_after_request_image_after_image():
    calls = []

    def encode_one(pixels, n_h, n_w, rows, columns, length):  # one image's encoder run
        calls.append((n_h, n_w, rows, columns, length))
        return pixels.flatten()[:1].expand(length, 2)

    encode_one.dtype, encode_one.w = torch.float32, {"image_start": torch.zeros(2)}
    tower = DeepseekV41ImageTower.__new__(DeepseekV41ImageTower)
    torch.nn.Module.__init__(tower)
    tower.encoder = encode_one

    def request(*images):  # (pixel value, patch grid, LLM grid, span length) per image
        fields = ("pixel_values", "image_grid_hw", "llm_grid_hw", "num_tokens")
        image = dict(zip(fields, map(list, zip(*images))))
        image["pixel_values"] = [
            torch.full((1, 3), float(value)) for value in image["pixel_values"]
        ]
        return MultimodalParams(multimodal_data={"image": image})

    first = request((1, (2, 2), (1, 1), 4), (2, (4, 4), (2, 2), 8))
    second = request((3, (2, 4), (1, 2), 5))
    spans = tower(**tower.build_batched_input([first, second]))
    assert calls == [(2, 2, 1, 1, 4), (4, 4, 2, 2, 8), (2, 4, 1, 2, 5)]
    assert spans[:, 0].tolist() == [1.0] * 4 + [2.0] * 8 + [3.0] * 5
    first.multimodal_data["image"]["num_tokens"].pop()
    with pytest.raises(ValueError, match="metadata lengths disagree"):
        tower.build_batched_input([first])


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
