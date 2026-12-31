# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the multimodal processor and profiler contracts."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm.inputs.multimodal import MultimodalItemMetadata
from tensorrt_llm.inputs.registry import (
    BaseMultimodalDummyInputsBuilder,
    BaseMultimodalInputProcessor,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(("paused", "other"), [(2, 3), (2, None), (None, 2)])
def test_concurrent_processor_options(paused: int | None, other: int | None) -> None:
    """Pause an encode after it sets the limit. The other request must still finish."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    configured, resume = Event(), Event()

    class PausingTokenizer(PreTrainedTokenizerFast):
        def set_truncation_and_padding(self, **kwargs) -> None:
            super().set_truncation_and_padding(**kwargs)
            if kwargs["max_length"] == paused:
                configured.set()
                assert resume.wait(10)

    backend = Tokenizer(WordLevel({"a": 0}, unk_token="a"))
    backend.pre_tokenizer = Whitespace()

    class Processor(BaseMultimodalInputProcessor):
        config = tokenizer = dtype = None
        _processor = SimpleNamespace(tokenizer=PausingTokenizer(tokenizer_object=backend))

        @property
        def processor(self) -> SimpleNamespace:
            return self._processor

        def call_with_text_prompt(self, inputs, sampling_params) -> tuple[list[int], None]:
            options = inputs.get("mm_processor_kwargs", {})
            return self.processor.tokenizer(inputs["prompt"], **options).input_ids, None

    processor = Processor(None, None, None)

    def run(limit: int | None) -> list[int]:
        inputs = {"prompt": "a a a a"}
        if limit is not None:
            inputs["mm_processor_kwargs"] = {"truncation": True, "max_length": limit}
        return processor(inputs, None)[0]

    resume.set()
    expected = run(paused), run(other)
    configured.clear()
    resume.clear()
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(run, paused)
        try:
            assert configured.wait(10)
            assert pool.submit(run, other).result(timeout=5) == expected[1]
        finally:
            resume.set()
        assert first.result(timeout=5) == expected[0]


def test_processor_options_without_hf_processor() -> None:
    class Processor(BaseMultimodalInputProcessor):
        config = tokenizer = dtype = None

        @property
        def processor(self) -> None:
            raise AttributeError("No Hugging Face processor")

        def call_with_text_prompt(self, inputs, sampling_params) -> tuple[list[int], None]:
            return [1], None

    inputs = {
        "prompt": "a",
        "multi_modal_data": {"image": [object()]},
        "mm_processor_kwargs": {"max_length": 1},
    }
    assert Processor(None, None, None)(inputs, None) == ([1], None)


def test_token_ids_expand_from_processed_video_grid():
    raw_video = "movie.mp4"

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
