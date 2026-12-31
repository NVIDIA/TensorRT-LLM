# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import re
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.models.modeling_llama import Llama4InputProcessor
from tensorrt_llm._torch.models.modeling_llava_next import \
    LlavaNextInputProcessor
from tensorrt_llm._torch.models.modeling_qwen3vl import \
    Qwen3VLInputProcessorBase
from tensorrt_llm.inputs.multimodal import MultimodalInput
from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def _make_qwen3_vl_config(hidden_size: int):
    text_config = SimpleNamespace(hidden_size=hidden_size,
                                  vocab_size=100,
                                  max_position_embeddings=128000,
                                  dtype=torch.float32)
    vision_config = SimpleNamespace(
        spatial_merge_size=2,
        temporal_patch_size=2,
        tokens_per_second=2,
        deepstack_visual_indexes=[0],
    )
    return SimpleNamespace(
        torch_dtype=torch.float32,
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=12,
        video_token_id=14,
        vision_start_token_id=11,
        vision_end_token_id=13,
    )


def _make_tokenizer(input_ids):
    tokenizer = Mock()
    tokenizer.return_value.input_ids = [torch.tensor(input_ids)]
    return tokenizer


class _PromptTokenizer:
    """Tokenizes Qwen-VL special tokens by id and other text to one id."""

    _PIECE_RE = re.compile(r"<\|[a-z_]+\|>|[^<]+")

    def __init__(self, config: SimpleNamespace, text_id: int = 5) -> None:
        self.special_ids = {
            "<|vision_start|>": config.vision_start_token_id,
            "<|image_pad|>": config.image_token_id,
            "<|vision_end|>": config.vision_end_token_id,
            "<|video_pad|>": config.video_token_id,
        }
        self.text_id = text_id

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.special_ids[token]

    def __call__(self, text: str, return_tensors: str) -> SimpleNamespace:
        ids = [
            self.special_ids.get(piece, self.text_id)
            for piece in self._PIECE_RE.findall(text)
        ]
        return SimpleNamespace(input_ids=torch.tensor([ids]))

    def decode(self, ids: list[int]) -> str:
        names = {v: k for k, v in self.special_ids.items()}
        return "".join(names.get(i, "text") for i in ids)


def _make_qwen3_vl_processor(
    config: SimpleNamespace,
    tokenizer: Mock,
    processor_cls: type[Qwen3VLInputProcessorBase] = Qwen3VLInputProcessorBase
) -> Qwen3VLInputProcessorBase:
    with patch("tensorrt_llm._torch.models.modeling_qwen2vl.AutoProcessor"
               ) as mock_auto_processor:
        mock_auto_processor.from_pretrained.return_value = Mock(
            mm_special_token_ids=None)
        return processor_cls(
            model_path="dummy_path",
            config=config,
            tokenizer=tokenizer,
            trust_remote_code=True,
        )


def test_qwen3_vl_attach_multimodal_embeddings_builds_mrope_config():
    hidden_size = 8
    config = _make_qwen3_vl_config(hidden_size)
    expected_embedding_width = hidden_size * (
        1 + len(config.vision_config.deepstack_visual_indexes))
    # The hook tokenizes one pad per image and repeats it to the image's rows.
    tokenizer = _make_tokenizer([
        7,
        config.vision_start_token_id,
        config.image_token_id,
        config.vision_end_token_id,
        8,
    ])
    tokenizer.convert_tokens_to_ids = {
        "<|image_pad|>": config.image_token_id,
        "<|video_pad|>": config.video_token_id,
    }.get
    processor = _make_qwen3_vl_processor(config, tokenizer)

    num_image_tokens = 4
    image_embedding = torch.arange(
        num_image_tokens * expected_embedding_width,
        dtype=torch.float32,
    ).reshape(num_image_tokens, expected_embedding_width)

    prompt_token_ids, extra_processed_inputs = processor.attach_multimodal_embeddings(
        {
            "prompt":
            "<|vision_start|><|image_pad|><|vision_end|>Describe this image."
        },
        {
            "image": [{
                "mm_embeddings": image_embedding,
                "image_grid_thw": [1, 4, 4]
            }]
        },
        SamplingParams(),
    )

    # In-vocab contract: placeholders stay as the real image_token_id (no
    # legacy OOV remap); the model engine locates mm positions via torch.isin.
    placeholder_id = config.image_token_id
    assert prompt_token_ids == [
        7,
        config.vision_start_token_id,
        placeholder_id,
        placeholder_id,
        placeholder_id,
        placeholder_id,
        config.vision_end_token_id,
        8,
    ]
    tokenizer.assert_called_once_with(
        "<|vision_start|><|image_pad|><|vision_end|>Describe this image.",
        return_tensors="pt")

    multimodal_data = extra_processed_inputs["multimodal_data"]
    torch.testing.assert_close(multimodal_data["multimodal_embedding"],
                               [image_embedding])

    mrope_config = multimodal_data["mrope_config"]
    expected_position_ids = torch.tensor(
        [
            [[0, 1, 2, 2, 2, 2, 4, 5]],
            [[0, 1, 2, 2, 3, 3, 4, 5]],
            [[0, 1, 2, 3, 2, 3, 4, 5]],
        ],
        dtype=torch.long,
    )
    torch.testing.assert_close(mrope_config["mrope_position_ids"],
                               expected_position_ids)
    torch.testing.assert_close(
        mrope_config["mrope_position_deltas"],
        torch.tensor([[-2]], dtype=torch.int32),
    )


def _attach(processor: BaseMultimodalInputProcessor, inputs: dict[str, Any],
            image_embeddings: Any) -> tuple[list[int], dict[str, Any] | None]:
    return processor.attach_multimodal_embeddings(inputs,
                                                  {"image": image_embeddings},
                                                  SamplingParams())


def _qwen_items(config: Any, *embeddings: torch.Tensor) -> list[dict[str, Any]]:
    """Pass each embedding with the grid Qwen-VL needs: one merged row of patches."""
    merge = config.vision_config.spatial_merge_size
    return [{
        "mm_embeddings": embedding,
        "image_grid_thw": [1, merge, merge * embedding.shape[0]]
    } for embedding in embeddings]


def test_qwen3_vl_attached_embeddings_are_keyed_by_content() -> None:
    config = _make_qwen3_vl_config(hidden_size=4)
    num_levels = 1 + len(config.vision_config.deepstack_visual_indexes)
    width = num_levels * config.text_config.hidden_size
    # Two back-to-back images of different sizes.
    processor = _make_qwen3_vl_processor(config, _PromptTokenizer(config))
    image = "<|vision_start|><|image_pad|><|vision_end|>"
    inputs = {"prompt": f"Compare {image}{image} pictures."}
    first = torch.full((3, width), 0.5, dtype=torch.bfloat16)
    second = torch.full((2, width), -0.5, dtype=torch.bfloat16)

    _, extra_processed_inputs = _attach(processor, inputs,
                                        _qwen_items(config, first, second))
    multimodal_input = extra_processed_inputs["multimodal_input"]
    hashes = multimodal_input.multimodal_hashes

    # Prompt: 5 <vs> img*3 <ve> <vs> img*2 <ve> 5.
    assert multimodal_input.multimodal_positions == [2, 7]
    assert multimodal_input.multimodal_lengths == [3, 2]
    assert multimodal_input.multimodal_run_positions == [2, 7]
    assert multimodal_input.multimodal_run_lengths == [3, 2]
    assert hashes[0] != hashes[1]
    cumsum = extra_processed_inputs["multimodal_data"][
        "multimodal_embed_mask_cumsum"]
    assert cumsum.tolist() == [0, 0, 1, 2, 3, 3, 3, 4, 5, 5, 5]

    same = _attach(processor, inputs,
                   _qwen_items(config, first.clone(), second.clone()))[1]
    assert same["multimodal_input"].multimodal_hashes == hashes
    swapped = _attach(processor, inputs, _qwen_items(config, second, first))[1]
    assert swapped["multimodal_input"].multimodal_hashes == hashes[::-1]
    changed = _attach(processor, inputs, _qwen_items(config, first,
                                                     second + 1))[1]
    assert changed["multimodal_input"].multimodal_hashes[0] == hashes[0]
    assert changed["multimodal_input"].multimodal_hashes[1] != hashes[1]


def test_qwen3_vl_attached_embedding_uuid_is_hashed_with_content() -> None:
    hidden_size = 8
    config = _make_qwen3_vl_config(hidden_size)
    embedding_width = hidden_size * (
        1 + len(config.vision_config.deepstack_visual_indexes))
    processor = _make_qwen3_vl_processor(config,
                                         _PromptTokenizer(config, text_id=7))
    embedding = torch.zeros(4, embedding_width)
    prompt = "Describe.<|vision_start|><|image_pad|><|vision_end|>"

    uuids = {"image": ["user-a"]}

    plain = _attach(processor, {"prompt": prompt},
                    _qwen_items(config, embedding))[1]["multimodal_input"]
    with_uuid = _attach(processor, {
        "prompt": prompt,
        "multi_modal_uuids": uuids
    }, _qwen_items(config, embedding))[1]["multimodal_input"]
    other_uuid = _attach(processor, {
        "prompt": prompt,
        "multi_modal_uuids": {
            "image": ["user-b"]
        }
    }, _qwen_items(config, embedding))[1]["multimodal_input"]
    other_embedding = _attach(processor, {
        "prompt": prompt,
        "multi_modal_uuids": uuids
    }, _qwen_items(config, embedding + 1))[1]["multimodal_input"]
    # Token IDs are decoded back to text before the hook runs.
    from_token_ids = _attach(
        processor, {
            "prompt_token_ids": [
                7, config.vision_start_token_id, config.image_token_id,
                config.vision_end_token_id
            ],
            "multi_modal_uuids":
            uuids
        }, _qwen_items(config, embedding))[1]["multimodal_input"]

    assert plain.multimodal_uuids is None
    assert with_uuid.multimodal_uuids == ["user-a"]
    assert with_uuid.multimodal_hashes != plain.multimodal_hashes
    assert other_uuid.multimodal_hashes != with_uuid.multimodal_hashes
    # The UUID is hashed with the content; it does not replace it.
    assert other_embedding.multimodal_hashes != with_uuid.multimodal_hashes
    assert from_token_ids.multimodal_uuids == ["user-a"]
    assert from_token_ids.multimodal_hashes == with_uuid.multimodal_hashes


def test_qwen3_vl_attached_embedding_grid_joins_its_hash() -> None:
    """The grid sets the item's mRoPE positions, so it is part of the key."""
    hidden_size = 8
    config = _make_qwen3_vl_config(hidden_size)
    embedding_width = hidden_size * (
        1 + len(config.vision_config.deepstack_visual_indexes))
    processor = _make_qwen3_vl_processor(config,
                                         _PromptTokenizer(config, text_id=7))
    embedding = torch.zeros(4, embedding_width)
    inputs = {
        "prompt": "Describe.<|vision_start|><|image_pad|><|vision_end|>",
        "multi_modal_uuids": {
            "image": ["user-a"]
        }
    }

    def hashes(grid: list[int]) -> list[str]:
        items = [{"mm_embeddings": embedding, "image_grid_thw": grid}]
        return _attach(processor, inputs,
                       items)[1]["multimodal_input"].multimodal_hashes

    # Both grids hold the same four rows at a spatial merge size of 2.
    assert hashes([1, 2, 8]) != hashes([1, 4, 4])
    assert hashes([1, 2, 8]) == hashes([1, 2, 8])


class _NoItemMetadataProcessor(Qwen3VLInputProcessorBase):

    def _attach_multimodal_embeddings_impl(
            self, inputs: dict[str, Any], multimodal_embedding: dict[str, Any],
            sampling_params: SamplingParams
    ) -> tuple[list[int], dict[str, Any]]:
        return [7], {
            "multimodal_data": {
                "multimodal_embedding": multimodal_embedding["image"]
            }
        }


def test_attached_embeddings_require_item_metadata() -> None:
    processor = _make_qwen3_vl_processor(_make_qwen3_vl_config(8),
                                         _make_tokenizer([7]),
                                         processor_cls=_NoItemMetadataProcessor)

    with pytest.raises(ValueError, match="MultimodalItemMetadata"):
        _attach(processor, {"prompt": "Describe."}, [torch.zeros(1, 16)])


def _make_llava_next_processor(
        hidden_size: int, image_token_index: int) -> LlavaNextInputProcessor:
    config = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=hidden_size,
                                    torch_dtype=torch.float32),
        torch_dtype=torch.float32,
        image_token_index=image_token_index,
        vocab_size=64,
    )
    with patch("tensorrt_llm._torch.models.modeling_llava_next.AutoProcessor"
               ) as mock_auto_processor:
        mock_auto_processor.from_pretrained.return_value = Mock(
            mm_special_token_ids=None)
        return LlavaNextInputProcessor(model_path="dummy_path",
                                       config=config,
                                       tokenizer=Mock(),
                                       trust_remote_code=True)


def test_llava_next_attached_embeddings_are_keyed_per_image() -> None:
    hidden_size = 8
    image_token_index = 32
    processor = _make_llava_next_processor(hidden_size, image_token_index)
    inputs = {
        "prompt_token_ids": [1, image_token_index, 5, image_token_index],
        "multi_modal_uuids": {
            "image": ["first", "second"]
        },
    }
    first = torch.zeros(3, hidden_size)
    second = torch.ones(3, hidden_size)

    prompt_token_ids, extra_processed_inputs = _attach(processor, inputs,
                                                       [first, second])
    multimodal_input = extra_processed_inputs["multimodal_input"]

    assert prompt_token_ids == [
        1, *[image_token_index] * 3, 5, *[image_token_index] * 3
    ]
    assert multimodal_input.multimodal_positions == [1, 5]
    assert multimodal_input.multimodal_lengths == [3, 3]
    # The processor also takes the images as one tensor split per placeholder.
    concatenated = _attach(processor, inputs, torch.cat([first, second]))[1]
    assert concatenated["multimodal_input"].multimodal_uuids == [
        "first", "second"
    ]
    assert (concatenated["multimodal_input"].multimodal_hashes ==
            multimodal_input.multimodal_hashes)
    with pytest.raises(ValueError,
                       match="UUID list length.*doesn't match.*image"):
        _attach(processor, {
            **inputs, "multi_modal_uuids": {
                "image": ["first"]
            }
        }, torch.cat([first, second]))
    changed = _attach(processor, inputs, [first, second + 1])[1]
    assert (changed["multimodal_input"].multimodal_hashes[0] ==
            multimodal_input.multimodal_hashes[0])
    assert (changed["multimodal_input"].multimodal_hashes[1]
            != multimodal_input.multimodal_hashes[1])
    # Each image is keyed with its own UUID.
    renamed = _attach(processor, {
        **inputs, "multi_modal_uuids": {
            "image": ["first", "other"]
        }
    }, [first, second])[1]["multimodal_input"]
    assert renamed.multimodal_hashes[0] == multimodal_input.multimodal_hashes[0]
    assert renamed.multimodal_hashes[1] != multimodal_input.multimodal_hashes[1]
    # Images of different sizes keep their own row counts.
    uneven = _attach(processor, inputs,
                     [first[:2], second])[1]["multimodal_input"]
    assert uneven.multimodal_positions == [1, 4]
    assert uneven.multimodal_lengths == [2, 3]

    error = r"^multi_modal_embeddings\['image'\] item 1.*'mm_embeddings'"
    with pytest.raises(ValueError, match=error):
        _attach(processor, inputs, [first, {}])


@pytest.mark.parametrize("prompt_token_ids,embeddings", [
    pytest.param([9, 9], [torch.ones(2, 4), torch.ones(2, 3)], id="list"),
    pytest.param([9], torch.ones(1, 2, 3), id="tensor"),
])
def test_llava_next_rejects_mismatched_embedding_width(
        prompt_token_ids: list[int],
        embeddings: torch.Tensor | list[torch.Tensor]) -> None:
    processor = _make_llava_next_processor(hidden_size=4, image_token_index=9)
    with pytest.raises(ValueError,
                       match="width 3 must match model hidden size 4"):
        _attach(processor, {"prompt_token_ids": prompt_token_ids}, embeddings)


@pytest.mark.parametrize("num_placeholders,items,num_items", [
    pytest.param(1, [], 0, id="empty"),
    pytest.param(1, [torch.ones(2, 4)] * 2, 2, id="extra-item"),
    pytest.param(2, [torch.ones(2, 4)], 1, id="missing-item"),
    pytest.param(2, torch.ones(1, 2, 4), 1, id="short-packed-tensor"),
])
def test_llava_next_rejects_mismatched_embedding_count(num_placeholders: int,
                                                       items: torch.Tensor
                                                       | list[torch.Tensor],
                                                       num_items: int) -> None:
    processor = _make_llava_next_processor(hidden_size=4, image_token_index=9)
    error = rf"image placeholders \({num_placeholders}\).*embeddings \({num_items}\)"
    with pytest.raises(ValueError, match=error):
        _attach(processor, {"prompt_token_ids": [9] * num_placeholders}, items)


def test_llava_next_rejects_an_expanded_view() -> None:
    processor = _make_llava_next_processor(hidden_size=4, image_token_index=9)
    # 1024 embedding vectors that all share one vector's storage.
    expanded = torch.ones(1, 4).expand(1024, 4)
    with pytest.raises(ValueError,
                       match="logical size larger than its backing storage"):
        _attach(processor, {"prompt_token_ids": [1, 9]}, [expanded])


_LLAMA4_PATCH, _LLAMA4_START, _LLAMA4_SEPARATOR, _LLAMA4_END = 40, 41, 43, 42
# One image: four patches in two tiles, framed by special tokens.
_LLAMA4_IMAGE_TOKENS = [
    _LLAMA4_START, _LLAMA4_PATCH, _LLAMA4_PATCH, _LLAMA4_SEPARATOR,
    _LLAMA4_PATCH, _LLAMA4_PATCH, _LLAMA4_END
]


def _make_llama4_processor(hidden_size: int,
                           token_ids: list[int]) -> Llama4InputProcessor:
    """Build a Llama 4 processor whose tokenizer returns `token_ids`."""
    config = SimpleNamespace(
        torch_dtype=torch.float32,
        text_config=SimpleNamespace(vocab_size=64, hidden_size=hidden_size),
        image_token_index=_LLAMA4_PATCH,
        boi_token_index=_LLAMA4_START,
        eoi_token_index=_LLAMA4_END,
    )
    tokenizer = Mock(vocab_size=64)
    tokenizer.return_value.input_ids = torch.tensor([token_ids])
    tokenizer.decode.return_value = "<|special|>"
    with patch("tensorrt_llm._torch.models.modeling_llama.AutoProcessor"
               ) as mock_auto_processor:
        mock_auto_processor.from_pretrained.return_value = Mock(
            fake_image_token="<|image|>",
            img_patch_token="<|patch|>",
            mm_special_token_ids=None)
        return Llama4InputProcessor(model_path="dummy_path",
                                    config=config,
                                    tokenizer=tokenizer)


def _llama4_item(embedding: torch.Tensor) -> dict[str, Any]:
    """One image item with the special tokens of `_LLAMA4_IMAGE_TOKENS`."""
    return {
        "mm_embeddings": embedding,
        "image_special_tokens": [_LLAMA4_START, _LLAMA4_SEPARATOR, _LLAMA4_END],
        "image_special_token_offsets": [0, 3, len(embedding) + 2],
    }


def test_llama4_attached_embeddings_are_keyed_per_image() -> None:
    hidden_size = 8
    processor = _make_llama4_processor(
        hidden_size, [1, *_LLAMA4_IMAGE_TOKENS, 5, *_LLAMA4_IMAGE_TOKENS, 2])

    def attach(*embeddings: torch.Tensor) -> MultimodalInput:
        items = [_llama4_item(embedding) for embedding in embeddings]
        return _attach(processor, {"prompt": "<|image|>Compare.<|image|>"},
                       items)[1]["multimodal_input"]

    first = torch.zeros(4, hidden_size)
    second = torch.ones(4, hidden_size)
    multimodal_input = attach(first, second)
    hashes = multimodal_input.multimodal_hashes

    assert multimodal_input.multimodal_positions == [2, 10]
    assert multimodal_input.multimodal_lengths == [4, 4]
    assert multimodal_input.multimodal_run_positions == [2, 5, 10, 13]
    assert multimodal_input.multimodal_run_lengths == [2, 2, 2, 2]
    assert hashes[0] != hashes[1]
    assert attach(second, first).multimodal_hashes == hashes[::-1]
    changed = attach(first, second + 1).multimodal_hashes
    assert changed[0] == hashes[0]
    assert changed[1] != hashes[1]


@pytest.mark.parametrize(
    "embedding,error",
    [
        pytest.param(torch.ones(4), "must have shape", id="rank-1"),
        pytest.param(torch.ones(4, 2, 4), "must have shape", id="rank-3"),
        # A ValueError rather than an assert, so `python -O` keeps the check.
        pytest.param(torch.ones(3, 4), "4 embedding slots", id="count"),
    ])
@patch("tensorrt_llm.inputs.multimodal_data.attached_embedding_hasher")
def test_llama4_rejects_malformed_attached_embedding(hasher: Mock,
                                                     embedding: torch.Tensor,
                                                     error: str) -> None:
    processor = _make_llama4_processor(4, [1, *_LLAMA4_IMAGE_TOKENS, 2])
    with pytest.raises(ValueError, match=error):
        _attach(processor, {"prompt": "<|image|>Describe."},
                [_llama4_item(embedding)])
    hasher.assert_not_called()


def test_llama4_rejects_mixed_embedding_ranks() -> None:
    processor = _make_llama4_processor(
        4, [1, *_LLAMA4_IMAGE_TOKENS, 5, *_LLAMA4_IMAGE_TOKENS, 2])
    items = [_llama4_item(torch.ones(4, 4)), _llama4_item(torch.ones(4))]
    with pytest.raises(ValueError, match="embedding 1 must have shape"):
        _attach(processor, {"prompt": "<|image|>Compare.<|image|>"}, items)


@pytest.mark.parametrize("with_grid", [False, True], ids=["tensor", "grid"])
def test_llava_next_embeddings_keep_tensor_list(with_grid):
    """Models without mRoPE take a plain list of tensors and ignore a grid."""
    processor = _make_llava_next_processor(hidden_size=4, image_token_index=9)
    embeddings = [torch.ones(3, 4), torch.zeros(2, 4)]
    items = embeddings
    if with_grid:
        # trtllm-serve passes an image_embeds part with a grid in this form.
        items = [{
            "mm_embeddings": embedding,
            "image_grid_thw": [1, 2, 2]
        } for embedding in embeddings]

    ids, extra = processor.attach_multimodal_embeddings(
        {"prompt_token_ids": [1, 9, 2, 9, 3]}, {"image": items},
        SamplingParams())

    assert ids == [1, 9, 9, 9, 2, 9, 9, 3]
    torch.testing.assert_close(extra["multimodal_data"]["multimodal_embedding"],
                               torch.cat(embeddings))


def test_llava_next_embeddings_accept_frame_dimension() -> None:
    processor = _make_llava_next_processor(hidden_size=4, image_token_index=9)
    embedding = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

    ids, extra = _attach(processor, {"prompt_token_ids": [1, 9, 3]},
                         [embedding])

    assert ids == [1, *([9] * 6), 3]
    assert extra is not None
    torch.testing.assert_close(extra["multimodal_data"]["multimodal_embedding"],
                               embedding.reshape(6, 4))


@pytest.mark.parametrize("items", [
    pytest.param([torch.zeros(4)], id="rank-one"),
    pytest.param([torch.zeros(2, 4), torch.zeros(1, 2, 4)], id="mixed-ranks"),
    pytest.param([torch.zeros(2, 4), torch.zeros(2, 2, 2, 4)],
                 id="unsupported-rank-after-valid-item"),
])
def test_llava_next_embeddings_reject_unsupported_ranks(
        items: list[torch.Tensor]) -> None:
    processor = _make_llava_next_processor(hidden_size=4, image_token_index=9)
    prompt = [1, *([9] * len(items)), 3]

    with pytest.raises(ValueError, match="2-D or 3-D"):
        _attach(processor, {"prompt_token_ids": prompt}, items)


if __name__ == "__main__":
    pytest.main([__file__])
