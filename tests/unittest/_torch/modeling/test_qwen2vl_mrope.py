# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers import Qwen2_5_VLConfig

from tensorrt_llm._torch.models import modeling_qwen2vl


@pytest.mark.cpu_only
@pytest.mark.parametrize("first_is_video", [True, False])
def test_mrope_positions_for_mixed_media_spans(first_is_video):
    config = Qwen2_5_VLConfig()
    start = config.vision_start_token_id
    end = config.vision_end_token_id
    first, other = config.video_token_id, config.image_token_id
    if not first_is_video:
        first, other = other, first
    input_ids = torch.tensor(
        [[start, first, end, start, first, first, end, start, other, other, end]]
    )
    first_grids = torch.tensor([[1, 2, 2], [1, 2, 4]])
    other_grid = torch.tensor([[1, 4, 2]])
    image_grid, video_grid = (
        (other_grid, first_grids) if first_is_video else (first_grids, other_grid)
    )

    positions, delta = modeling_qwen2vl.Qwen2VLInputProcessorBase.get_rope_index(
        config, input_ids, image_grid_thw=image_grid, video_grid_thw=video_grid
    )
    expected = torch.tensor(
        [
            [0, 1, 2, 3, 4, 4, 6, 7, 8, 8, 10],
            [0, 1, 2, 3, 4, 4, 6, 7, 8, 9, 10],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 10],
        ]
    )
    torch.testing.assert_close(positions[:, 0], expected)
    torch.testing.assert_close(delta, torch.tensor([[0]]))
