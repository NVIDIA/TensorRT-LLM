# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next NVFP4 multimodal declarations and vision tower contracts."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.configs import Qwen4ExpVisionConfig
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (
    modeling,
    vision,
)
from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLInputProcessorBase

__extra_import_path__ = [".."]
from _multimodal import check_declarations, check_grouped_tower, requires_blackwell  # noqa: E402


@pytest.mark.cpu_only
def test_the_class_declares_what_the_shared_base_needs() -> None:
    check_declarations(
        modeling.ModelingV2Qwen38FlashNextNvfp4Sm10xDefaultForConditionalGeneration,
        modeling.ModelingV2Qwen38FlashNextNvfp4Sm10xDefault,
        modeling.Qwen4ExpDefaultModelingV2,
        vision.VisionTower,
    )


@pytest.mark.cpu_only
def test_profiling_inputs_fill_the_item_budget_with_legal_frames():
    processor = Qwen3VLInputProcessorBase.__new__(Qwen3VLInputProcessorBase)
    processor._config = SimpleNamespace(vision_config=Qwen4ExpVisionConfig())
    processor._processor = SimpleNamespace(
        image_processor=SimpleNamespace(size={"shortest_edge": 65_536, "longest_edge": 16_777_216}),
        video_processor=SimpleNamespace(
            size={"shortest_edge": 4_096, "longest_edge": 25_165_824}, min_frames=4, max_frames=768
        ),
    )
    with torch.device("meta"):
        tower = vision.VisionTower(processor.config.vision_config, torch.bfloat16)
    budgets = tower.get_mm_max_tokens_per_item(processor)
    assert budgets == {"image": 32_768, "video": 49_152}
    # Keep the large pixel allocation on meta while the processor builds the grid on the CPU.
    with patch.object(
        torch, "zeros", side_effect=lambda shape, **kw: torch.empty(shape, device="meta", **kw)
    ):
        for modality, budget in budgets.items():
            data = tower.get_dummy_mm_data(
                processor, max_num_encoder_tokens=budget, mm_counts={modality: 1}, dtype=tower.dtype
            )
            ((frames, height, width),) = data[modality][f"{modality}_grid_thw"].tolist()
            assert frames * height * width == budget
            assert height * width <= 32_768


@requires_blackwell
def test_qwen4_exp_grouped_tower_matches_independent_items(monkeypatch: pytest.MonkeyPatch) -> None:
    check_grouped_tower(vision, monkeypatch)
