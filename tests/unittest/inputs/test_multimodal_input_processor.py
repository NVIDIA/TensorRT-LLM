# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the multimodal processor and profiler contracts."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm.inputs.multimodal import MultimodalItemMetadata
from tensorrt_llm.inputs.registry import (
    BaseMultimodalDummyInputsBuilder,
    BaseMultimodalInputProcessor,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("raw_video", ["movie.mp4", torch.zeros(3, 4, 4, 3), [object()]])
def test_token_ids_expand_from_processed_video_grid(raw_video):
    class Processor(BaseMultimodalInputProcessor):
        supports_token_id_mm_expansion = True
        config = SimpleNamespace(video_token_id=8)
        processor = SimpleNamespace(mm_token_ids=torch.tensor([8]))
        tokenizer = dtype = None

        def get_text_with_mm_placeholders(self, counts):
            assert counts == {"video": 2}
            return "<video> <video>"

        def call_with_text_prompt(self, inputs, sampling_params):
            assert inputs["multi_modal_data"]["video"][1] is raw_video
            return [8, 8, 0, 8, 0, 8, 8], {
                "multimodal_data": {
                    "video": {"video_grid_thw": torch.tensor([[2, 1, 2], [1, 1, 1]])}
                }
            }

        def get_mm_item_metadata(self, ids, data, mm_item_order=None):
            grids = data["video"]["video_grid_thw"]
            return MultimodalItemMetadata(
                [("video", 0), ("video", 1)], output_embedding_lengths=grids.prod(1).tolist()
            )

        def expand_prompt_token_ids_for_mm(self, ids, lengths, **kwargs):
            assert ids == [10, 8, 8] and lengths == [4, 1]
            return [10, 8, 8, 0, 8, 0, 8, 8], None

        def get_vocab_size(self):
            return 10

    processor = Processor(None, None, None)
    ids, _ = processor(
        {"prompt_token_ids": [10, 8, 8], "multi_modal_data": {"video": [object(), raw_video]}}, None
    )
    assert ids == [10, 8, 8, 0, 8, 0, 8, 8]


class _StubBuilder(BaseMultimodalDummyInputsBuilder):
    """Minimal concrete builder that satisfies the abstract properties.

    Doesn't run any real processor / tokenizer — these tests only exercise the
    default base-class behavior, never a deterministic-sizing implementation.
    """

    @property
    def tokenizer(self):
        return None

    @property
    def config(self):
        return None

    @property
    def model_path(self):
        return ""


def test_get_mm_max_tokens_per_item_default_empty():
    assert _StubBuilder().get_mm_max_tokens_per_item() == {}


def test_get_dummy_mm_data_default_raises_not_implemented():
    builder = _StubBuilder()
    with pytest.raises(NotImplementedError):
        builder.get_dummy_mm_data(max_num_encoder_tokens=1024, mm_counts={"image": 4})
