# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the multimodal processor and profiler contracts."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from transformers.processing_utils import ProcessingKwargs, ProcessorMixin

from tensorrt_llm.inputs.multimodal import MultimodalItemMetadata
from tensorrt_llm.inputs.registry import (
    BaseMultimodalDummyInputsBuilder,
    BaseMultimodalInputProcessor,
)

pytestmark = pytest.mark.cpu_only


class _TextProcessor(ProcessorMixin):
    tokenizer: PreTrainedTokenizerFast


class _TokenizerProcessor(BaseMultimodalInputProcessor):
    config = tokenizer = dtype = None

    def __init__(self, tokenizer: PreTrainedTokenizerFast) -> None:
        super().__init__(None, None, None)
        self._processor = _TextProcessor()
        self._processor.tokenizer = tokenizer

    @property
    def processor(self) -> _TextProcessor:
        return self._processor

    def call_with_text_prompt(self, inputs, sampling_params) -> tuple[list[int], None]:
        options = inputs.get("mm_processor_kwargs", {})
        merged = self.processor._merge_kwargs(ProcessingKwargs, **options)
        return self.processor.tokenizer(inputs["prompt"], **merged["text_kwargs"]).input_ids, None


_LIMIT = {"truncation": True, "max_length": 2}


@pytest.mark.parametrize(
    ("paused", "other", "expected_paused", "expected_other"),
    [
        pytest.param(_LIMIT, {"truncation": True, "max_length": 3}, [0] * 2, [0] * 3, id="limits"),
        pytest.param(_LIMIT, {}, [0] * 2, [0] * 4, id="limit-first"),
        pytest.param({}, _LIMIT, [0] * 4, [0] * 2, id="plain-first"),
        pytest.param({"text_kwargs": _LIMIT}, {}, [0] * 2, [0] * 4, id="text_kwargs"),
        pytest.param({"common_kwargs": _LIMIT}, {}, [0] * 2, [0] * 4, id="common_kwargs"),
        pytest.param({"padding": "max_length"}, {}, [0] * 4 + [1, 1], [0] * 4, id="padding"),
    ],
)
def test_concurrent_processor_options(
    paused: dict, other: dict, expected_paused: list[int], expected_other: list[int]
) -> None:
    """Pause the first encode after setup. The other request must still finish."""
    configured, resume = Event(), Event()

    class PausingTokenizer(PreTrainedTokenizerFast):
        def set_truncation_and_padding(self, **kwargs) -> None:
            super().set_truncation_and_padding(**kwargs)
            if not configured.is_set():
                configured.set()
                assert resume.wait(10)

    backend = Tokenizer(WordLevel({"a": 0, "[PAD]": 1}, unk_token="a"))
    backend.pre_tokenizer = Whitespace()
    processor = _TokenizerProcessor(
        PausingTokenizer(tokenizer_object=backend, pad_token="[PAD]", model_max_length=6)
    )

    def run(options: dict) -> list[int]:
        inputs = {"prompt": "a a a a"}
        if options:
            inputs["mm_processor_kwargs"] = options
        return processor(inputs, None)[0]

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(run, paused)
        try:
            assert configured.wait(10)
            assert pool.submit(run, other).result(timeout=5) == expected_other
        finally:
            resume.set()
        assert first.result(timeout=5) == expected_paused


def test_private_tokenizer() -> None:
    from tokenizers.decoders import Fuse
    from tokenizers.normalizers import Lowercase
    from tokenizers.processors import TemplateProcessing

    backend = Tokenizer(WordLevel({"a": 0, "[UNK]": 1}, unk_token="[UNK]"))
    backend.normalizer = Lowercase()
    backend.decoder = Fuse()
    backend.pre_tokenizer = Whitespace()
    backend.add_tokens(["extra"])
    backend.add_special_tokens(["[CLS]"])
    backend.post_processor = TemplateProcessing(single="[CLS] $A", special_tokens=[("[CLS]", 3)])
    original = PreTrainedTokenizerFast(tokenizer_object=backend, cls_token="[CLS]")
    processor = _TokenizerProcessor(original)
    local = processor._with_private_tokenizer({"prompt": "A EXTRA"})
    assert isinstance(local, _TokenizerProcessor)
    private = local.processor.tokenizer
    assert private.backend_tokenizer is not original.backend_tokenizer

    for tokenizer in (original, private):
        encoded = tokenizer("A EXTRA", return_special_tokens_mask=True)
        assert encoded.input_ids == [3, 0, 2]
        assert encoded.special_tokens_mask == [1, 0, 0]
        assert tokenizer.decode(encoded.input_ids, skip_special_tokens=False) == "[CLS]aextra"
        assert tokenizer.decode(encoded.input_ids, skip_special_tokens=True) == "aextra"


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
