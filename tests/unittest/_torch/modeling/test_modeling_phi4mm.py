# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models.modeling_phi4mm import (
    _IMAGE_SPECIAL_TOKEN_ID,
    vision_encoder_forward,
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "widths, compile_encoder", [((1, 3), False), ((2, 2), False), ((1, 3), True)]
)
def test_phi4mm_vision_crop_batch(widths, compile_encoder, monkeypatch):
    monkeypatch.setenv("TLLM_MULTIMODAL_ENCODER_TORCH_COMPILE", str(int(compile_encoder)))
    crop_counts = [1 + w for w in widths]
    max_crops = max(crop_counts)
    crop_ids = torch.arange(2 * max_crops, dtype=torch.float32).view(2, max_crops)
    pixels = crop_ids[:, :, None, None, None].expand(-1, -1, 1, 2, 2)
    masks = torch.ones(2, max_crops, 2, 2)
    masks[1, 0, 1, 1] = 0
    calls = []

    def get_img_features(values, attention_mask):
        calls.append((values, attention_mask))
        return values.flatten(1).unsqueeze(-1)

    projection = torch.nn.Linear(4, 1)
    with torch.no_grad():
        projection.weight.fill_(0.25)
        projection.bias.zero_()
    image_embed = SimpleNamespace(
        crop_size=2,
        base_feat_height_target=2,
        base_feat_height_reduction=2,
        image_dim_out=1,
        hd_transform_order="glb_sub",
        sub_GN=torch.full((1, 1, 1, 4), -1.0),
        glb_GN=torch.full((1, 1, 4), -2.0),
        img_projection=projection,
        get_img_features=get_img_features,
        drop=None,
    )
    # Each one-row image has a global crop, newline, separator, local crops and newline.
    expected = []
    for ids, count in zip(crop_ids.tolist(), crop_counts):
        expected.extend([ids[0], -1, -2, *ids[1:count], -1])
    input_ids = torch.full((1, len(expected)), _IMAGE_SPECIAL_TOKEN_ID)
    output = vision_encoder_forward(
        image_embed,
        input_ids,
        pixels,
        image_sizes=torch.tensor([(2, 2 * w) for w in widths]),
        image_attention_mask=masks,
        wte=lambda ids: pixels.new_zeros((*ids.shape, 1)),
    )
    ((seen_pixels, seen_masks),) = calls
    encoded_counts = [max_crops] * len(widths) if compile_encoder else crop_counts
    torch.testing.assert_close(
        seen_pixels, torch.cat([row[:n] for row, n in zip(pixels, encoded_counts)])
    )
    torch.testing.assert_close(
        seen_masks, torch.cat([row[:n] for row, n in zip(masks, encoded_counts)]).bool()
    )
    torch.testing.assert_close(output, torch.tensor(expected).reshape_as(output))
