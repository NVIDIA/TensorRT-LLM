# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the multimodal processor and profiler contracts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
)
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


def test_get_mm_max_tokens_per_item_without_dummy_returns_none():
    assert _StubBuilder().get_mm_max_tokens_per_item() is None


def test_raw_dummy_maximum_uses_the_processed_item_cost():
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator

    class RawProcessor(_StubBuilder, BaseMultimodalInputProcessor):
        supported_modalities = frozenset({"image"})
        processor = None
        dtype = torch.float32
        include_encoder_cost = True

        def get_mm_token_ids(self):
            return torch.tensor([42])

        def get_vocab_size(self):
            return 100

        def get_dummy_mm_data(self, *, max_num_encoder_tokens, mm_counts, dtype=None):
            width = min(12, max_num_encoder_tokens or 12)
            images = [Image.new("RGB", (width, 1)) for _ in range(mm_counts["image"])]
            return {"prompt": "<image>" * len(images), "multi_modal_data": {"image": images}}

        def call_with_text_prompt(self, inputs, sampling_params):
            images = inputs["multi_modal_data"]["image"]
            width = images[0].width
            n = len(images)
            metadata = MultimodalItemMetadata(
                [("image", i) for i in range(n)],
                [width] * n if self.include_encoder_cost else None,
                [width // 2] * n,
            )
            return ([0] + [42] * (width // 2)) * n, {
                "multimodal_data": {MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata}
            }

    processor = RawProcessor("", None, None)
    assert processor.get_mm_max_tokens_per_item() == {"image": 12}
    assert processor.get_mm_max_tokens_per_item(8) == {"image": 8}
    creator = object.__new__(KvCacheCreator)
    creator._model_engine = SimpleNamespace(
        model=Mock(spec=MultimodalModelMixin, dtype=torch.float32),
        input_processor=processor,
        encoder_batch_size=8,
        encoder_max_num_tokens=24,
    )
    creator._profiling_stage_data = None
    creator._llm_args = SimpleNamespace(disable_mm_encoder=False)
    (batch,), token_cap, item_cap = creator._create_dummy_encoder_inputs()
    assert (token_cap, item_cap) == (24, 8)
    assert batch.item_metadata is not None
    assert batch.item_metadata.encoder_token_lengths == (12, 12)
    processor.include_encoder_cost = False
    with pytest.raises(ValueError, match="encoder_token_lengths"):
        processor.get_mm_max_tokens_per_item()
    creator._model_engine.input_processor = _StubBuilder()
    assert creator._create_dummy_encoder_inputs() is None


def test_get_dummy_mm_data_default_raises_not_implemented():
    builder = _StubBuilder()
    with pytest.raises(NotImplementedError):
        builder.get_dummy_mm_data(max_num_encoder_tokens=1024, mm_counts={"image": 4})
