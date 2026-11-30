# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declarations and grouped vision encoding shared by both Qwen3.8-Flash-Next targets."""

from types import ModuleType

import pytest
import torch

from tensorrt_llm._torch.configs import Qwen4ExpVisionConfig
from tensorrt_llm._torch.modeling_v2.multimodal import MultimodalModelForCausalLM
from tensorrt_llm._utils import get_sm_version

requires_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="The Qwen4-Exp vision component requires a supported Blackwell GPU.",
)


# Qwen3.8-Flash-Next's vision config, one block deep.
_VISION = dict(
    deepstack_visual_indexes=[],
    depth=1,
    dtype="bfloat16",
    hidden_act="gelu_pytorch_tanh",
    hidden_size=1152,
    in_channels=3,
    intermediate_size=4304,
    num_heads=16,
    num_position_embeddings=2304,
    out_hidden_size=2560,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
)


def one_block_tower(vision: ModuleType) -> torch.nn.Module:
    vcfg = Qwen4ExpVisionConfig(**_VISION)
    with torch.device("cuda"):
        tower = vision.VisionTower(vcfg, torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(7)
    for param in tower.w.values():
        param.data.copy_(torch.randn(param.shape, generator=gen, device="cuda") * 0.02)
    tower._w = vision._vision_views(tower.w, tower.depth)
    return tower


def check_declarations(model: type[MultimodalModelForCausalLM], llm: type, tower: type) -> None:
    assert issubclass(model, MultimodalModelForCausalLM)
    assert model.llm_class is llm
    spec = model.mm_encoders["vision"]
    assert spec.cls is tower
    assert spec.weight_prefix == "model.visual." and spec.modalities == ("image", "video")
    assert model.llm_requires_input_ids
    assert model.supports_encoder_cache and model.supports_mm_encoder_item_scheduling
    assert model.supports_vision_gpu_normalize
    assert model.supported_encoder_attention_backends == {"vision": frozenset()}


@torch.inference_mode()
def check_grouped_tower(vision: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    tower = one_block_tower(vision)
    # The final video frame shares a call with the next image.
    monkeypatch.setattr(vision, "VISION_CALL_MAX_PATCHES", 96)
    grid = [(4, 4, 8), (1, 8, 8), (1, 12, 8)]
    rng = torch.Generator(device="cuda").manual_seed(17)
    pixels = [
        torch.randn(t * h * w, tower.pixel_width, dtype=tower.dtype, device="cuda", generator=rng)
        for t, h, w in grid
    ]
    independent = torch.cat(
        [tower(item, torch.tensor([shape])) for item, shape in zip(pixels, grid, strict=True)]
    )
    grouped = tower(torch.cat(pixels), torch.tensor(grid))
    num_tokens = sum(t * h * w for t, h, w in grid) // _VISION["spatial_merge_size"] ** 2
    assert grouped.shape == independent.shape == (num_tokens, _VISION["out_hidden_size"])
    assert torch.isfinite(independent).all() and torch.equal(grouped, independent)
