# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import pickle
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.models.modeling_qwen3vl import (
    Qwen3VLInputProcessorBase,
    _expand_prompt_token_ids_for_mm_handoff,
)
from tensorrt_llm._torch.shared_tensor import (
    SharedTensorContainer,
    _SharedTensorRebuildMethodRegistry,
)
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalParams,
)
from tensorrt_llm.inputs.registry import (
    BaseMultimodalInputProcessor,
    create_input_processor_with_hash,
)
from tensorrt_llm.llmapi.llm import LLM, BaseLLM, PreprocessedInputs
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


_VISION_START_TOKEN_ID = 151652
_VISION_END_TOKEN_ID = 151653
_IMAGE_TOKEN_ID = 151655
_VIDEO_TOKEN_ID = 151656


class _FakeTokenizer:
    def __init__(self, input_ids):
        self.input_ids = input_ids

    def __call__(self, prompt, return_tensors=None):
        assert prompt == "video prompt"
        assert return_tensors == "pt"
        return SimpleNamespace(input_ids=torch.tensor([self.input_ids]))


def test_qwen3vl_disagg_video_prompt_expands_video_placeholder():
    """Video placeholder expands to one token per encoder embedding."""
    processor = object.__new__(Qwen3VLInputProcessorBase)
    processor._config = SimpleNamespace(
        image_token_id=_IMAGE_TOKEN_ID,
        video_token_id=_VIDEO_TOKEN_ID,
        vision_start_token_id=_VISION_START_TOKEN_ID,
        text_config=SimpleNamespace(hidden_size=16),
        vision_config=SimpleNamespace(deepstack_visual_indexes=[]),
    )
    processor._tokenizer = _FakeTokenizer(
        [11, _VISION_START_TOKEN_ID, _VIDEO_TOKEN_ID, _VISION_END_TOKEN_ID, 12]
    )

    prompt_token_ids, params = processor.build_disagg_prefill_multimodal_inputs(
        {"prompt": "video prompt"},
        [{"tensor_size": (3, 16)}],
        mm_hashes=[[1] * 8],
    )

    # In-vocab contract: the video placeholder expands to the real
    # _VIDEO_TOKEN_ID (no legacy OOV remap).
    assert prompt_token_ids == [
        11,
        _VISION_START_TOKEN_ID,
        _VIDEO_TOKEN_ID,
        _VIDEO_TOKEN_ID,
        _VIDEO_TOKEN_ID,
        _VISION_END_TOKEN_ID,
        12,
    ]
    assert params.multimodal_input.multimodal_lengths == [4]
    assert params.multimodal_input.multimodal_positions == [1]
    assert params.item_metadata.item_refs == (("video", 0),)
    assert params.item_metadata.output_embedding_lengths == (3,)
    assert params.multimodal_input.multimodal_item_run_cu_offsets == [0, 1]
    assert params.multimodal_input.multimodal_run_positions == [1]
    assert params.multimodal_input.multimodal_run_lengths == [4]
    assert params.multimodal_data["special_token_offsets"] == [0]


def test_qwen3vl_disagg_mixed_prompt_layout_preserves_item_order():
    """Image and video handoff metadata follows prompt order."""
    # NOTE: This locks in helper behavior—but it doesn't map to a supported runtime path today
    # because Qwen3-VL EPD is single-modality only as of adding this test.
    input_ids = torch.tensor(
        [
            _VISION_START_TOKEN_ID,
            _IMAGE_TOKEN_ID,
            _VISION_END_TOKEN_ID,
            42,
            _VISION_START_TOKEN_ID,
            _VIDEO_TOKEN_ID,
            _VISION_END_TOKEN_ID,
        ]
    )

    prompt_token_ids, params = _expand_prompt_token_ids_for_mm_handoff(
        input_ids,
        [{"tensor_size": (2, 16)}, {"tensor_size": (3, 16)}],
        image_token_id=_IMAGE_TOKEN_ID,
        video_token_id=_VIDEO_TOKEN_ID,
        vision_start_token_id=_VISION_START_TOKEN_ID,
        mm_hashes=[[1] * 8, [2] * 8],
    )

    # In-vocab contract: placeholders expand to the real image / video token ids.
    assert prompt_token_ids == [
        _VISION_START_TOKEN_ID,
        _IMAGE_TOKEN_ID,
        _IMAGE_TOKEN_ID,
        _VISION_END_TOKEN_ID,
        42,
        _VISION_START_TOKEN_ID,
        _VIDEO_TOKEN_ID,
        _VIDEO_TOKEN_ID,
        _VIDEO_TOKEN_ID,
        _VISION_END_TOKEN_ID,
    ]
    assert params.multimodal_input.multimodal_lengths == [3, 4]
    assert params.multimodal_input.multimodal_positions == [0, 5]
    assert params.multimodal_input.multimodal_item_run_cu_offsets == [0, 1, 2]
    assert params.multimodal_input.multimodal_run_positions == [0, 5]
    assert params.multimodal_input.multimodal_run_lengths == [3, 4]
    assert params.item_metadata.item_refs == (("image", 0), ("video", 0))
    assert params.item_metadata.output_embedding_lengths == (2, 3)
    assert params.multimodal_data["special_token_offsets"] == [0, 3]


def test_qwen3vl_disagg_prompt_layout_requires_handle_per_placeholder():
    """Each prompt placeholder must have a matching MM handle."""
    with pytest.raises(ValueError, match="placeholders=1, mm_handles=0"):
        _expand_prompt_token_ids_for_mm_handoff(
            torch.tensor([1, 2, 3]),
            [],
            image_token_id=2,
            video_token_id=4,
            vision_start_token_id=1,
        )


@pytest.mark.parametrize("model", ["qwen2.5", "llava", "kimi"])
def test_disagg_image_processors_return_common_params(model):
    from tensorrt_llm._torch.models.modeling_kimi_k25 import KimiK25InputProcessor
    from tensorrt_llm._torch.models.modeling_llava_next import LlavaNextInputProcessor
    from tensorrt_llm._torch.models.modeling_qwen2vl import Qwen2_5VLInputProcessorBase

    processor_cls = {
        "qwen2.5": Qwen2_5VLInputProcessorBase,
        "llava": LlavaNextInputProcessor,
        "kimi": KimiK25InputProcessor,
    }[model]
    processor = object.__new__(processor_cls)
    processor._config = SimpleNamespace(
        image_token_id=_IMAGE_TOKEN_ID,
        image_token_index=_IMAGE_TOKEN_ID,
        text_config=SimpleNamespace(hidden_size=16),
    )
    if isinstance(processor, KimiK25InputProcessor):
        processor._media_placeholder_token_id = _IMAGE_TOKEN_ID
    processor._tokenizer = _FakeTokenizer([11, _IMAGE_TOKEN_ID, 12, _IMAGE_TOKEN_ID, 13])
    handles = [{"tensor_size": (2, 16)}, {"tensor_size": (3, 16)}]
    hashes = [[1] * 8, [2] * 8]

    tokens, params = processor.build_disagg_prefill_multimodal_inputs(
        {"prompt": "video prompt"}, handles, mm_hashes=hashes
    )

    assert tokens == [11, _IMAGE_TOKEN_ID, _IMAGE_TOKEN_ID, 12, *([_IMAGE_TOKEN_ID] * 3), 13]
    assert isinstance(params, MultimodalParams)
    assert params.multimodal_data["multimodal_embedding"] is handles
    assert params.get_item_layout() == ((("image", 0), ("image", 1)), (2, 3))
    assert params.item_metadata.encoder_token_lengths is None
    assert params.multimodal_input.multimodal_hashes is hashes
    assert params.multimodal_input.multimodal_positions == [1, 4]
    assert params.multimodal_input.multimodal_lengths == [2, 3]


@pytest.mark.parametrize("deepstack_levels", [0, 3])
def test_disagg_preprocess_keeps_processor_params_and_mrope(monkeypatch, deepstack_levels):
    processor = object.__new__(Qwen3VLInputProcessorBase)
    processor._processor = SimpleNamespace()
    processor._config = SimpleNamespace(
        image_token_id=_IMAGE_TOKEN_ID,
        video_token_id=_VIDEO_TOKEN_ID,
        vision_start_token_id=_VISION_START_TOKEN_ID,
        text_config=SimpleNamespace(hidden_size=16, vocab_size=151936),
        vision_config=SimpleNamespace(deepstack_visual_indexes=list(range(deepstack_levels))),
    )
    processor._tokenizer = _FakeTokenizer(
        [11, _VISION_START_TOKEN_ID, _VIDEO_TOKEN_ID, _VISION_END_TOKEN_ID, 12]
    )
    llm = object.__new__(LLM)
    llm.input_processor = processor
    llm._hf_model_config = SimpleNamespace(is_encoder_decoder=False)
    handles = [{"tensor_size": (3, 16 * (1 + deepstack_levels))}]
    mrope_ids = {"position_ids": "handle", "tensor_size": [3, 1, 7]}
    mrope_deltas = {"position_deltas": "handle", "tensor_size": [1, 1]}
    disagg = DisaggregatedParams(
        request_type="context_and_generation",
        multimodal_embedding_handles=handles,
        multimodal_hashes=[[1] * 8],
        mrope_position_ids_handle=mrope_ids,
        mrope_position_deltas_handle=mrope_deltas,
    )
    build = processor.build_disagg_prefill_multimodal_inputs
    built = []

    def capture(*args, **kwargs):
        result = build(*args, **kwargs)
        built.append(result[1])
        return result

    monkeypatch.setattr(processor, "build_disagg_prefill_multimodal_inputs", capture)
    tokens, prompt, params, encoder_tokens = llm._preprocess(
        {"prompt": "video prompt"}, SamplingParams(), disagg
    )

    assert params is built[0]
    assert prompt == "video prompt"
    assert encoder_tokens is None
    assert params.get_item_layout() == ((("video", 0),), (3,))
    assert params.multimodal_data["multimodal_embedding"] is handles
    assert params.multimodal_data["mrope_config"]["mrope_position_ids"] is mrope_ids
    assert params.multimodal_data["mrope_config"]["mrope_position_deltas"] is mrope_deltas
    cumsum = params.multimodal_data["multimodal_embed_mask_cumsum"]
    assert cumsum.device.type == "cpu"
    # Only video embedding positions advance the mask; framing and text do not.
    assert cumsum.tolist() == [0, 0, 1, 2, 3, 3, 3]
    assert cumsum.numel() == len(tokens)
    assert params.encoder_state is None
    assert params.encoder_event is None


def test_disagg_decode_rebuilds_only_mrope_params():
    llm = object.__new__(BaseLLM)
    llm._hf_model_config = SimpleNamespace(is_encoder_decoder=False)
    mrope_ids, mrope_deltas = {"position_ids": "handle"}, {"position_deltas": "handle"}
    disagg = DisaggregatedParams(
        request_type="generation_only",
        mrope_position_ids_handle=mrope_ids,
        mrope_position_deltas_handle=mrope_deltas,
    )

    _, _, params, _ = llm._preprocess({"prompt_token_ids": [10, 11]}, SamplingParams(), disagg)

    assert params.item_metadata is None
    assert params.multimodal_input is None
    assert params.multimodal_data == {
        "mrope_config": {"mrope_position_ids": mrope_ids, "mrope_position_deltas": mrope_deltas}
    }


@pytest.mark.parametrize("model", ["qwen2.5", "qwen3"])
def test_external_embeddings_reuse_common_item_metadata(model):
    from tensorrt_llm._torch.models.modeling_qwen2vl import Qwen2_5VLInputProcessorBase

    cls = Qwen3VLInputProcessorBase if model == "qwen3" else Qwen2_5VLInputProcessorBase
    processor = object.__new__(cls)
    processor._config = SimpleNamespace(
        image_token_id=_IMAGE_TOKEN_ID,
        video_token_id=_VIDEO_TOKEN_ID,
        vision_start_token_id=_VISION_START_TOKEN_ID,
        text_config=SimpleNamespace(
            hidden_size=16, vocab_size=152064, max_position_embeddings=128000
        ),
        vision_config=SimpleNamespace(
            deepstack_visual_indexes=[], spatial_merge_size=2, temporal_patch_size=2
        ),
    )
    processor._processor = SimpleNamespace()
    compact = [11, _IMAGE_TOKEN_ID, 12, _IMAGE_TOKEN_ID, 13]
    processor._tokenizer = Mock(return_value=SimpleNamespace(input_ids=torch.tensor([compact])))
    processor._tokenizer.convert_tokens_to_ids = {
        "<|image_pad|>": _IMAGE_TOKEN_ID,
        "<|video_pad|>": _VIDEO_TOKEN_ID,
    }.get
    mrope_config = {"mrope_position_deltas": torch.zeros(1, dtype=torch.int32)}
    processor.get_mrope_config = lambda *args: mrope_config
    embeddings = [torch.ones(4, 16), torch.ones(9, 16)]
    items = [
        {"mm_embeddings": embeddings[0], "image_grid_thw": [1, 4, 4]},
        {"mm_embeddings": embeddings[1], "image_grid_thw": [1, 6, 6]},
    ]

    result, extra = processor.attach_multimodal_embeddings(
        {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|> and <|vision_start|><|image_pad|><|vision_end|>"
        },
        {"image": items},
        SamplingParams(),
    )
    params = MultimodalParams(
        multimodal_input=extra["multimodal_input"], multimodal_data=extra["multimodal_data"]
    )

    # One pad per image is tokenized, then repeated to the image's rows.
    image = "<|vision_start|><|image_pad|><|vision_end|>"
    processor._tokenizer.assert_called_once_with(image + " and " + image, return_tensors="pt")
    assert result == [11, *([_IMAGE_TOKEN_ID] * 4), 12, *([_IMAGE_TOKEN_ID] * 9), 13]
    assert params.get_item_layout() == ((("image", 0), ("image", 1)), (4, 9))
    assert params.multimodal_data["multimodal_embedding"] == embeddings
    assert params.multimodal_data["mrope_config"] is mrope_config
    assert params.multimodal_input.multimodal_positions == [1, 6]
    assert params.multimodal_input.multimodal_lengths == [4, 9]


def test_qwen3vl_video_token_count_sums_single_video_grid_rows():
    """One logical video may be represented by multiple processor grid rows."""
    processor = object.__new__(Qwen3VLInputProcessorBase)
    processor._config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )

    assert (
        processor.get_num_tokens_per_video(
            video=[],
            video_grid_thw=torch.tensor([[1, 8, 10], [1, 8, 10]]),
        )
        == 40
    )


@pytest.fixture(params=[False, True], ids=["no-special-ids", "special-ids"])
def video_handoff(request):
    """Build the hashing path's layout with and without optional special-token IDs."""
    processor = object.__new__(Qwen3VLInputProcessorBase)
    processor._config = SimpleNamespace(
        image_token_id=_IMAGE_TOKEN_ID,
        video_token_id=_VIDEO_TOKEN_ID,
        vision_start_token_id=_VISION_START_TOKEN_ID,
        text_config=SimpleNamespace(hidden_size=16, vocab_size=200000),
        vision_config=SimpleNamespace(deepstack_visual_indexes=[]),
    )
    processor._processor = SimpleNamespace()
    if request.param:
        processor._processor.mm_special_token_ids = torch.tensor([_VISION_START_TOKEN_ID])
    processor.multimodal_hashing_supported = True
    processor.get_num_tokens_per_video = Mock(return_value=6 if request.param else 4)
    processor._tokenizer = _FakeTokenizer(
        [11, _VISION_START_TOKEN_ID, _VIDEO_TOKEN_ID, _VISION_END_TOKEN_ID, 12]
    )
    # Two frame groups, separated by timestamp text (70/71 and 72/73).
    token_ids = [
        11,
        70,
        71,
        _VISION_START_TOKEN_ID,
        _VIDEO_TOKEN_ID,
        _VIDEO_TOKEN_ID,
        _VISION_END_TOKEN_ID,
        72,
        73,
        _VISION_START_TOKEN_ID,
        _VIDEO_TOKEN_ID,
        _VIDEO_TOKEN_ID,
        _VISION_END_TOKEN_ID,
        12,
    ]
    processed = {
        "multimodal_data": {
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                item_refs=[("video", 0)],
                encoder_token_lengths=[16],
                output_embedding_lengths=[4],
            ),
        }
    }
    with patch.object(Qwen3VLInputProcessorBase, "__call__", return_value=(token_ids, processed)):
        _, hashed = create_input_processor_with_hash(processor)(
            {"prompt": "video prompt", "multi_modal_data": {"video": [[torch.zeros(2, 2, 3)]]}},
            SamplingParams(max_tokens=1),
        )
    return processor, token_ids, MultimodalParams(**hashed)


@pytest.mark.parametrize("hashing_enabled", [True, False])
def test_encoder_handoff_preserves_video_timestamps(video_handoff, hashing_enabled):
    """Keep timestamps and sparse visual runs with or without hashing metadata."""
    processor, token_ids, params = video_handoff
    expected = params.multimodal_input
    expected_offsets = params.multimodal_data.get("special_token_offsets")
    if not hashing_enabled:
        params.multimodal_input = None
    layout = processor.get_disagg_prefill_inputs(token_ids, params)
    handles = [{"tensor_size": [4, 16]}]
    result_ids, result_params = processor.build_disagg_prefill_multimodal_inputs(
        {"prompt": "video prompt"},
        handles,
        mm_hashes=[[1] * 8],
        encoder_inputs=layout,
    )
    result = result_params.multimodal_input
    assert result_ids == token_ids
    assert result.multimodal_positions == expected.multimodal_positions
    assert result.multimodal_lengths == expected.multimodal_lengths
    assert result_params.item_metadata.output_embedding_lengths == (4,)
    assert result.multimodal_item_run_cu_offsets == expected.multimodal_item_run_cu_offsets
    assert result.multimodal_run_positions == expected.multimodal_run_positions
    assert result.multimodal_run_lengths == expected.multimodal_run_lengths
    assert result_params.multimodal_data.get("special_token_offsets") == expected_offsets
    assert result_params.item_metadata.item_refs == (("video", 0),)
    if processor.get_mm_special_token_ids() is None:
        assert result.multimodal_lengths == [4]
        assert result.multimodal_run_positions == [4, 10]
        assert "special_token_offsets" not in result_params.multimodal_data


@pytest.mark.parametrize("round_trip", ["json", "pickle"])
def test_encoder_layout_survives_handoff_serialization(video_handoff, round_trip):
    """Restore a typed encoder layout after JSON or pickle transport."""
    processor, token_ids, params = video_handoff
    original = DisaggregatedParams(
        multimodal_embedding_handles=[{"tensor_size": [4, 16]}],
        multimodal_hashes=[[1] * 8],
        multimodal_input_layout=processor.get_disagg_prefill_inputs(token_ids, params),
    )
    if round_trip == "json":
        restored = DisaggregatedParams(**json.loads(json.dumps(asdict(original))))
    else:
        restored = pickle.loads(pickle.dumps(original))
    assert restored == original
    assert restored.multimodal_input_layout.prompt_token_ids == token_ids


def test_prefill_consumes_encoder_layout_and_rejects_stale_positions(video_handoff):
    """Use exact encoder tokens and reject mRoPE positions for a different prompt."""
    processor, token_ids, params = video_handoff
    llm = object.__new__(LLM)
    llm.input_processor = processor
    llm._is_encoder_decoder_model = Mock(return_value=False)
    handoff = DisaggregatedParams(
        request_type="context_and_generation",
        multimodal_embedding_handles=[{"tensor_size": [4, 16]}],
        multimodal_hashes=[[1] * 8],
        multimodal_input_layout=processor.get_disagg_prefill_inputs(token_ids, params),
        mrope_position_ids_handle={"tensor_size": [3, 1, len(token_ids)]},
        mrope_position_deltas_handle={"tensor_size": [1, 1]},
    )
    result_ids, _, result_mm, _ = llm._preprocess(
        {"prompt": "video prompt"},
        SamplingParams(max_tokens=1),
        handoff,
    )
    assert result_ids == token_ids
    assert result_mm.multimodal_input.multimodal_hashes == [[1] * 8]
    assert (
        result_mm.multimodal_input.multimodal_run_positions
        == params.multimodal_input.multimodal_run_positions
    )
    assert result_mm.multimodal_data.get("special_token_offsets") == params.multimodal_data.get(
        "special_token_offsets"
    )
    assert ("special_token_offsets" in result_mm.multimodal_data) == (
        "special_token_offsets" in params.multimodal_data
    )
    assert result_mm.multimodal_data["multimodal_embed_mask_cumsum"].tolist() == [
        0,
        0,
        0,
        0,
        1,
        2,
        2,
        2,
        2,
        2,
        3,
        4,
        4,
        4,
    ]
    # An older encoder omits layout; rebuilding this video cannot match its mRoPE.
    handoff.multimodal_input_layout = None
    with pytest.raises(ValueError, match="mRoPE.*prompt"):
        llm._preprocess({"prompt": "video prompt"}, SamplingParams(max_tokens=1), handoff)


@pytest.mark.parametrize(
    "identity, match",
    [
        ("v1:other", "multimodal embedding 1 was encoded by another"),
        ("", "multimodal embedding 1 was encoded by another"),
        (0, "multimodal embedding 1: encoder_identity must be a string"),
        (None, "multimodal embedding 1: encoder_identity must be a string"),
    ],
)
def test_prefill_checks_the_identity_of_every_handoff_item(video_handoff, identity, match):
    """A foreign or malformed handoff identity is rejected wherever its item sits."""
    processor, _, _ = video_handoff
    processor.__dict__["encoder_identity"] = "v1:own"
    llm = object.__new__(LLM)
    llm.input_processor = processor
    llm._is_encoder_decoder_model = Mock(return_value=False)
    handoff = DisaggregatedParams(
        request_type="context_and_generation",
        multimodal_embedding_handles=[
            {"tensor_size": [4, 16], "metadata": {"encoder_identity": "v1:own"}},
            {"tensor_size": [4, 16], "metadata": {"encoder_identity": identity}},
        ],
        multimodal_hashes=[[1] * 8, [2] * 8],
    )
    with pytest.raises(ValueError, match=match):
        llm._preprocess({"prompt": "video prompt"}, SamplingParams(max_tokens=1), handoff)


@pytest.mark.parametrize(
    "shape,error,match",
    [
        ([4], ValueError, "rank 2"),
        ([4, 8], RuntimeError, "hidden size 16"),
        ([3, 16], ValueError, "embedding lengths"),
    ],
)
def test_encoder_layout_does_not_bypass_handle_validation(video_handoff, shape, error, match):
    """Reject embedding handles with incompatible rank, width, or row count."""
    processor, token_ids, params = video_handoff
    layout = processor.get_disagg_prefill_inputs(token_ids, params)
    with pytest.raises(error, match=match):
        processor.build_disagg_prefill_multimodal_inputs(
            {},
            [{"tensor_size": shape}],
            encoder_inputs=layout,
        )


def test_encoder_layout_owns_its_metadata(video_handoff):
    """Keep exported and consumed layouts independent of caller-owned metadata."""
    processor, token_ids, params = video_handoff
    expected_positions = list(params.multimodal_input.multimodal_run_positions)
    layout = processor.get_disagg_prefill_inputs(token_ids, params)
    restored_ids, restored_params = processor.build_disagg_prefill_multimodal_inputs(
        {},
        [{"tensor_size": [4, 16]}],
        mm_hashes=[[1] * 8],
        encoder_inputs=layout,
    )
    restored_ids.append(99)
    restored_params.multimodal_input.multimodal_run_positions[0] = 0
    assert layout.prompt_token_ids == token_ids
    assert layout.multimodal_run_positions == expected_positions
    layout.prompt_token_ids.append(100)
    layout.multimodal_run_positions[0] = 1
    assert token_ids[-1] == 12
    assert params.multimodal_input.multimodal_run_positions == expected_positions


@pytest.mark.parametrize("modality", ["image", "video"])
def test_multiple_items_without_hashing_keep_prompt_order(video_handoff, modality):
    """Recover ordered per-item runs from token masks when hashing is unavailable."""
    processor, video_ids, _ = video_handoff
    image_ids = [
        11,
        _VISION_START_TOKEN_ID,
        _IMAGE_TOKEN_ID,
        _IMAGE_TOKEN_ID,
        _VISION_END_TOKEN_ID,
        12,
    ]
    item_ids = image_ids if modality == "image" else video_ids
    item_embeddings = 2 if modality == "image" else 4
    params = MultimodalParams(
        multimodal_data={
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [(modality, 0), (modality, 1)],
                output_embedding_lengths=[item_embeddings, item_embeddings],
            ),
        }
    )
    layout = processor.get_disagg_prefill_inputs(item_ids + item_ids, params)
    assert layout.prompt_token_ids == item_ids + item_ids
    has_special_ids = processor.get_mm_special_token_ids() is not None
    if modality == "image":
        positions = [1, 7] if has_special_ids else [2, 8]
        assert layout.multimodal_positions == positions
        assert layout.multimodal_lengths == ([3, 3] if has_special_ids else [2, 2])
        assert layout.multimodal_item_run_cu_offsets == [0, 1, 2]
        assert layout.multimodal_run_positions == positions
        assert layout.special_token_offsets == ([0, 3] if has_special_ids else None)
        assert layout.item_types == [0, 0]
    else:
        assert layout.multimodal_positions == ([3, 17] if has_special_ids else [4, 18])
        assert layout.multimodal_lengths == ([6, 6] if has_special_ids else [4, 4])
        assert layout.multimodal_item_run_cu_offsets == [0, 2, 4]
        assert layout.multimodal_run_positions == (
            [3, 9, 17, 23] if has_special_ids else [4, 10, 18, 24]
        )
        assert layout.special_token_offsets == ([0, 3, 6, 9] if has_special_ids else None)
        assert layout.item_types == [1, 1]

    restored_ids, restored = processor.build_disagg_prefill_multimodal_inputs(
        {},
        [{"tensor_size": [item_embeddings, 16]}] * 2,
        mm_hashes=[[1] * 8, [2] * 8],
        encoder_inputs=layout,
    )
    assert restored_ids == item_ids + item_ids
    assert restored.item_metadata.item_refs == ((modality, 0), (modality, 1))
    assert restored.item_metadata.output_embedding_lengths == (item_embeddings, item_embeddings)
    assert restored.multimodal_input.multimodal_run_positions == layout.multimodal_run_positions


@pytest.mark.parametrize("item_types", [None, [2]])
def test_encoder_layout_rejects_unknown_item_types(video_handoff, item_types):
    """Reject handoffs that cannot be mapped to Qwen image/video items."""
    processor, token_ids, params = video_handoff
    layout = processor.get_disagg_prefill_inputs(token_ids, params)
    layout.item_types = item_types
    with pytest.raises(ValueError, match="identify each image or video item"):
        processor.build_disagg_prefill_multimodal_inputs(
            {}, [{"tensor_size": [4, 16]}], encoder_inputs=layout
        )


@pytest.mark.parametrize(
    "data",
    [
        None,
        {},
        {
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [], output_embedding_lengths=[]
            )
        },
    ],
)
def test_no_layout_for_text_only_inputs(video_handoff, data):
    """Leave prompt reconstruction unchanged when there are no visual embeddings."""
    processor, _, _ = video_handoff
    params = MultimodalParams(multimodal_data=data)
    assert processor.get_disagg_prefill_inputs([1, 2, 3], params) is None
    assert (
        BaseMultimodalInputProcessor.get_disagg_prefill_inputs(processor, [1, 2, 3], params) is None
    )


def test_legacy_image_handoff_still_works(video_handoff):
    """Accept image handles without a layout while requiring paired mRoPE metadata."""
    processor, _, _ = video_handoff
    processor._tokenizer = _FakeTokenizer(
        [11, _VISION_START_TOKEN_ID, _IMAGE_TOKEN_ID, _VISION_END_TOKEN_ID, 12]
    )
    llm = object.__new__(LLM)
    llm.input_processor = processor
    llm._is_encoder_decoder_model = Mock(return_value=False)
    handoff = DisaggregatedParams(
        request_type="context_and_generation",
        multimodal_embedding_handles=[{"tensor_size": [2, 16]}],
        multimodal_hashes=[[1] * 8],
        mrope_position_ids_handle={"tensor_size": [3, 1, 6]},
        mrope_position_deltas_handle={"tensor_size": [1, 1]},
    )
    ids, _, mm, _ = llm._preprocess(
        {"prompt": "video prompt"}, SamplingParams(max_tokens=1), handoff
    )
    assert ids == [
        11,
        _VISION_START_TOKEN_ID,
        _IMAGE_TOKEN_ID,
        _IMAGE_TOKEN_ID,
        _VISION_END_TOKEN_ID,
        12,
    ]
    assert mm.multimodal_input.multimodal_lengths == [3]
    handoff.mrope_position_deltas_handle = None
    with pytest.raises(ValueError, match="position IDs require position deltas"):
        llm._preprocess({"prompt": "video prompt"}, SamplingParams(max_tokens=1), handoff)


@pytest.mark.parametrize("invalid_layout", [[], "layout", {"prompt_token_ids": [1, 2]}])
def test_invalid_layout_is_rejected_at_deserialization(invalid_layout):
    """Reject unsupported payload types and incomplete layout dictionaries."""
    with pytest.raises(TypeError):
        DisaggregatedParams(multimodal_input_layout=invalid_layout)


@pytest.mark.parametrize("identity", ["no metadata", None, "v1:own"])
@pytest.mark.parametrize("existing_params", [False, True])
def test_encoder_submits_layout_without_mutating_caller_params(
    video_handoff, existing_params, identity
):
    """Attach the layout to submitted parameters without modifying the caller's copy.

    Exported item metadata names the encoder when the checkpoint has an identity.
    """
    processor, token_ids, params = video_handoff
    if identity != "no metadata":
        params.multimodal_data["multimodal_embedding_metadata"] = [
            {"video_grid_thw": [2, 4, 4]},
            {"video_grid_thw": [1, 4, 4]},
        ]
        # Shadows the cached property, which would read the checkpoint.
        processor.__dict__["encoder_identity"] = identity
    encoder = object.__new__(LLM)
    encoder.shutdown = Mock()
    encoder._encode_only = False
    encoder.args = SimpleNamespace(mm_encoder_only=True, return_perf_metrics=False)
    encoder.input_processor = processor
    encoder._executor = Mock()
    encoder._executor.is_shutdown.return_value = False
    encoder._prepare_sampling_params = Mock(return_value=SamplingParams(max_tokens=1))
    encoder._preprocess = Mock(return_value=(token_ids, "video prompt", params, None))
    encoder._check_arguments = Mock()
    encoder._post_processor_hook = None
    original = (
        DisaggregatedParams(request_type="context_and_generation", disagg_request_id=7)
        if existing_params
        else None
    )
    with patch("tensorrt_llm.llmapi.llm.RequestOutput._from_generation_result"):
        encoder.generate_async({"prompt": "video prompt"}, disaggregated_params=original)
    submitted = encoder._executor.generate_async.call_args.kwargs["disaggregated_params"]
    assert submitted.request_type == "context_and_generation"
    assert submitted.multimodal_input_layout.prompt_token_ids == token_ids
    if original is not None:
        assert submitted.disagg_request_id == 7
        assert submitted is not original
        assert original.multimodal_input_layout is None
    if identity != "no metadata":
        stamped = {"encoder_identity": identity} if identity else {}
        assert params.multimodal_data["multimodal_embedding_metadata"] == [
            {"video_grid_thw": [2, 4, 4], **stamped},
            {"video_grid_thw": [1, 4, 4], **stamped},
        ]


@pytest.mark.parametrize("preprocessed", [False, True])
@pytest.mark.parametrize("request_type", ["context_only", "context_and_generation"])
def test_prefill_drops_consumed_layout_before_executor(video_handoff, preprocessed, request_type):
    """Submit only engine-needed metadata while preserving the caller's handoff."""
    processor, token_ids, params = video_handoff
    llm = object.__new__(LLM)
    llm.shutdown = Mock()
    llm._encode_only = False
    llm.args = SimpleNamespace(mm_encoder_only=False, return_perf_metrics=False)
    llm.input_processor = processor
    llm._executor = Mock()
    llm._executor.is_shutdown.return_value = False
    llm._is_encoder_decoder_model = Mock(return_value=False)
    llm._prepare_sampling_params = Mock(return_value=SamplingParams(max_tokens=1))
    llm._configure_bart_decoder_prefix = Mock()
    llm._check_arguments = Mock()
    llm._post_processor_hook = None
    original = DisaggregatedParams(
        request_type=request_type,
        disagg_request_id=7,
        multimodal_embedding_handles=[{"tensor_size": [4, 16]}],
        multimodal_hashes=[[1] * 8],
        multimodal_input_layout=processor.get_disagg_prefill_inputs(token_ids, params),
        mrope_position_ids_handle={"tensor_size": [3, 1, len(token_ids)]},
        mrope_position_deltas_handle={"tensor_size": [1, 1]},
    )
    expected = asdict(original)
    inputs = {"prompt": "video prompt"}
    if preprocessed:
        ids, _, mm_params, encoder_ids = llm._preprocess(
            inputs, SamplingParams(max_tokens=1), original
        )
        inputs = PreprocessedInputs(ids, mm_params, encoder_ids)
    with patch("tensorrt_llm.llmapi.llm.RequestOutput._from_generation_result"):
        llm.generate_async(inputs, disaggregated_params=original)
    submitted = llm._executor.generate_async.call_args
    assert submitted.args[0] == token_ids
    assert submitted.kwargs["multimodal_params"].multimodal_data["multimodal_embedding"] == (
        original.multimodal_embedding_handles
    )
    assert asdict(original) == expected
    expected["multimodal_input_layout"] = None
    assert asdict(submitted.kwargs["disaggregated_params"]) == expected


@pytest.mark.parametrize(
    "entry,rejection",
    [
        ("generate_async", "too_long"),
        ("generate_async", "invalid_hidden"),
        ("preprocess", "invalid_hidden"),
        ("preprocessed_inputs", "too_long"),
        ("preprocessed_inputs", "shutdown"),
        ("preprocessed_token_only", "too_long"),
        ("preprocessed_token_only", "shutdown"),
        ("cpu_duplicate_raw", "shutdown"),
        ("cpu_shared_prepared_and_raw", "too_long"),
        ("generate_async", "foreign_identity"),
        ("preprocess", "foreign_identity"),
        ("generate_async", None),
    ],
)
def test_prefill_releases_each_handoff_export_it_does_not_submit(
    video_handoff, monkeypatch, entry, rejection
):
    """Release every encoder export exactly once when prefill rejects before submit."""
    processor, token_ids, params = video_handoff
    llm = object.__new__(BaseLLM)
    llm._encode_only = False
    llm.args = SimpleNamespace(mm_encoder_only=False, return_perf_metrics=False)
    llm.input_processor = processor
    llm._executor = Mock()
    llm._executor.is_shutdown.return_value = rejection == "shutdown"
    llm._executor.generate_async.side_effect = RuntimeError("submitted")
    llm._is_encoder_decoder_model = Mock(return_value=False)
    llm._prepare_sampling_params = Mock(return_value=SamplingParams(max_tokens=1))
    llm._check_arguments = Mock(
        side_effect=ValueError("too long") if rejection == "too_long" else None
    )

    def export(size):
        return {
            "method_key": _SharedTensorRebuildMethodRegistry.REBUILD_CUDA,
            "tensor_size": size,
            "storage_handle": "handle",
            "storage_device": 0,
        }

    if entry in ("cpu_duplicate_raw", "cpu_shared_prepared_and_raw"):
        cpu_view = torch.zeros((4, 16), dtype=torch.float32)
        if entry == "cpu_duplicate_raw":
            # Two independent dump_to_dict() calls on the same CPU view produce equal
            # descriptors, each incrementing the shared-storage refcount once.
            exports = [
                SharedTensorContainer.from_tensor(cpu_view).dump_to_dict(),
                SharedTensorContainer.from_tensor(cpu_view).dump_to_dict(),
            ]
            assert exports[0] == exports[1]
            handoff = DisaggregatedParams(
                request_type="context_and_generation",
                multimodal_embedding_handles=exports,
            )
            inputs = {"prompt": "video prompt"}
        else:
            single_export = SharedTensorContainer.from_tensor(cpu_view).dump_to_dict()
            exports = [single_export]
            handoff = DisaggregatedParams(
                request_type="context_and_generation",
                multimodal_embedding_handles=[dict(single_export)],
            )
            inputs = PreprocessedInputs(
                prompt_token_ids=token_ids,
                multimodal_params=MultimodalParams(
                    multimodal_data={"multimodal_embedding": [single_export]}
                ),
            )
        released = []
        real_release = SharedTensorContainer.release_dict

        def record_cpu_release(handle):
            real_release(handle)
            released.append(handle)

        monkeypatch.setattr(SharedTensorContainer, "release_dict", record_cpu_release)
        with pytest.raises((ValueError, RuntimeError), match="too long|shutting down"):
            llm.generate_async(inputs, disaggregated_params=handoff)
        assert not llm._executor.generate_async.called
        assert len(released) == len(exports)
        assert released == exports
        return

    width = 17 if rejection == "invalid_hidden" else 16
    handoff = DisaggregatedParams(
        request_type="context_and_generation",
        multimodal_embedding_handles=[export([4, width])],
        multimodal_hashes=[[1] * 8],
        multimodal_input_layout=processor.get_disagg_prefill_inputs(token_ids, params),
        mrope_position_ids_handle=export([3, 1, len(token_ids)]),
        mrope_position_deltas_handle=export([1, 1]),
    )
    exports = [
        *handoff.multimodal_embedding_handles,
        handoff.mrope_position_ids_handle,
        handoff.mrope_position_deltas_handle,
    ]
    if rejection == "foreign_identity":
        processor.__dict__["encoder_identity"] = "v1:own"
        handoff.multimodal_embedding_handles[0]["metadata"] = {"encoder_identity": "v1:other"}
    released = Mock()
    monkeypatch.setattr(SharedTensorContainer, "release_dict", released)
    inputs = {"prompt": "video prompt"}
    if entry == "preprocessed_inputs":
        inputs = llm.preprocess(inputs, disaggregated_params=handoff)
    elif entry == "preprocessed_token_only":
        inputs = PreprocessedInputs(prompt_token_ids=token_ids, multimodal_params=None)
    run = llm.preprocess if entry == "preprocess" else llm.generate_async

    with pytest.raises(
        (ValueError, RuntimeError),
        match="too long|hidden size|shutting down|another vision encoder|submitted",
    ):
        run(inputs, disaggregated_params=handoff)

    if rejection is None:
        assert llm._executor.generate_async.called
        released.assert_not_called()
    else:
        assert not llm._executor.generate_async.called
        assert sorted(id(call.args[0]) for call in released.call_args_list) == sorted(
            map(id, exports)
        )


@pytest.mark.parametrize(
    "source,failure,entry",
    [
        ("borrowed", "missing_features", "preprocess"),
        ("borrowed", "decoder_prefix", "generate_async"),
        ("local", "missing_features", "generate_async"),
        ("local", "decoder_prefix", "preprocess"),
    ],
)
def test_encoder_decoder_rejection_releases_each_export_once(monkeypatch, source, failure, entry):
    """Release borrowed handoff and locally created exports once on encoder-decoder rejection."""
    token_ids = [11, 12, 13]

    def export(size, tag):
        return {
            "method_key": _SharedTensorRebuildMethodRegistry.REBUILD_CUDA,
            "tensor_size": size,
            "storage_handle": tag,
            "storage_device": 0,
        }

    exports = [export([3, 1, len(token_ids)], "ids"), export([1, 1], "deltas")]
    llm = object.__new__(BaseLLM)
    llm._encode_only = False
    llm.args = SimpleNamespace(
        mm_encoder_only=False,
        disable_mm_encoder=False,
        return_perf_metrics=False,
        multimodal_config=None,
    )
    llm.input_processor = SimpleNamespace(requires_encoder_features=failure == "missing_features")
    llm._executor = Mock()
    llm._executor.is_shutdown.return_value = False
    llm._is_encoder_decoder_model = Mock(return_value=True)
    llm._prepare_sampling_params = Mock(return_value=SamplingParams(max_tokens=1))
    llm._get_decoder_prompt_token_ids = Mock(
        side_effect=ValueError("decoder_start_token_id is required")
    )
    released = Mock()
    monkeypatch.setattr(SharedTensorContainer, "release_dict", released)
    if source == "borrowed":
        inputs = {"prompt_token_ids": token_ids}
        handoff = DisaggregatedParams(
            request_type="context_and_generation",
            mrope_position_ids_handle=exports[0],
            mrope_position_deltas_handle=exports[1],
        )
    else:
        inputs = {"prompt": "image prompt", "multi_modal_data": {"image": [object()]}}
        handoff = None
        mrope = {
            "mrope_position_ids": torch.zeros((3, 1, len(token_ids)), dtype=torch.long),
            "mrope_position_deltas": torch.zeros((1, 1), dtype=torch.long),
        }
        monkeypatch.setattr(
            "tensorrt_llm.llmapi.llm.create_input_processor_with_hash",
            lambda proc, **kwargs: lambda inputs, sampling_params: (
                token_ids,
                {"multimodal_data": {"mrope_config": mrope}},
            ),
        )
        export_iter = iter(exports)
        monkeypatch.setattr(
            SharedTensorContainer,
            "from_tensor",
            classmethod(
                lambda cls, tensor: SimpleNamespace(dump_to_dict=lambda: next(export_iter))
            ),
        )

    run = llm.preprocess if entry == "preprocess" else llm.generate_async
    with pytest.raises(ValueError, match="encoder input|decoder_start_token_id"):
        run(inputs, disaggregated_params=handoff)

    assert not llm._executor.generate_async.called
    assert sorted(id(call.args[0]) for call in released.call_args_list) == sorted(map(id, exports))


def test_partial_release_failure_detaches_handles_before_openengine_abandon(
    video_handoff, monkeypatch
):
    """Detaching handles before release prevents abandon() from double-releasing on partial error."""
    from tensorrt_llm.grpc.openengine.servicer import _PreprocessingWork

    processor, token_ids, params = video_handoff
    llm = object.__new__(BaseLLM)
    llm._encode_only = False
    llm.args = SimpleNamespace(mm_encoder_only=False, return_perf_metrics=False)
    llm.input_processor = processor
    llm._executor = Mock()
    llm._executor.is_shutdown.return_value = False
    llm._is_encoder_decoder_model = Mock(return_value=False)
    llm._prepare_sampling_params = Mock(return_value=SamplingParams(max_tokens=1))
    llm._check_arguments = Mock(side_effect=ValueError("too long"))

    def export(size, tag):
        return {
            "method_key": _SharedTensorRebuildMethodRegistry.REBUILD_CUDA,
            "tensor_size": size,
            "storage_handle": tag,
            "storage_device": 0,
        }

    handoff = DisaggregatedParams(
        request_type="context_and_generation",
        multimodal_embedding_handles=[export([4, 16], "embed")],
        multimodal_hashes=[[1] * 8],
        multimodal_input_layout=processor.get_disagg_prefill_inputs(token_ids, params),
        mrope_position_ids_handle=export([3, 1, len(token_ids)], "mrope_ids"),
        mrope_position_deltas_handle=export([1, 1], "mrope_deltas"),
    )
    exports = [
        *handoff.multimodal_embedding_handles,
        handoff.mrope_position_ids_handle,
        handoff.mrope_position_deltas_handle,
    ]
    work = _PreprocessingWork()
    prepared = work.run(
        lambda: llm.preprocess({"prompt": "video prompt"}, disaggregated_params=handoff)
    )

    attempted = []

    def release_dict(handle):
        attempted.append(id(handle))
        if len(attempted) == 2:
            raise RuntimeError("ipc release failed")

    monkeypatch.setattr(SharedTensorContainer, "release_dict", release_dict)
    with pytest.raises(ValueError, match="too long"):
        llm.generate_async(prepared, disaggregated_params=handoff)

    assert sorted(attempted) == sorted(map(id, exports))
    # Subsequent OpenEngine abandon() must not release any handle a second time.
    work.abandon()
    assert sorted(attempted) == sorted(map(id, exports))


def test_batched_generate_isolates_scalar_disaggregated_params_and_rejects_shared_handles(
    video_handoff, monkeypatch
):
    """Batched generate() isolates empty scalar params per prompt and forbids shared IPC handles."""
    processor, token_ids, _ = video_handoff
    llm = object.__new__(BaseLLM)
    llm._encode_only = False
    llm.tokenizer = None
    llm.args = SimpleNamespace(
        mm_encoder_only=False,
        disable_mm_encoder=False,
        return_perf_metrics=False,
        multimodal_config=None,
    )
    llm.input_processor = processor
    llm._is_encoder_decoder_model = Mock(return_value=False)
    llm._prepare_sampling_params = Mock(return_value=SamplingParams(max_tokens=1))
    llm._configure_bart_decoder_prefix = Mock()
    llm._post_processor_hook = None
    llm._check_arguments = Mock(
        side_effect=lambda prompt_len, *args, **kwargs: (
            (_ for _ in ()).throw(ValueError("too long")) if prompt_len > 20 else None
        )
    )

    queued = []
    llm._executor = Mock()
    llm._executor.is_shutdown.return_value = False
    llm._executor.generate_async.side_effect = lambda *args, **kwargs: (
        queued.append(kwargs),
        SimpleNamespace(result=lambda: None, metrics_dict={}),
    )[1]

    mrope_ids = torch.zeros((3, 1, len(token_ids)), dtype=torch.long)
    mrope_deltas = torch.zeros((1, 1), dtype=torch.long)

    def fake_processor(inputs, sampling_params):
        return token_ids, {
            "multimodal_data": {
                "mrope_config": {
                    "mrope_position_ids": mrope_ids,
                    "mrope_position_deltas": mrope_deltas,
                }
            }
        }

    def export(size, tag):
        return {
            "method_key": _SharedTensorRebuildMethodRegistry.REBUILD_CUDA,
            "tensor_size": size,
            "storage_handle": tag,
            "storage_device": 0,
        }

    exported_handles = [
        export([3, 1, len(token_ids)], "a_ids"),
        export([1, 1], "a_deltas"),
    ]
    export_iter = iter(exported_handles)
    release_counts = {id(h): 0 for h in exported_handles}

    monkeypatch.setattr(
        "tensorrt_llm.llmapi.llm.create_input_processor_with_hash",
        lambda proc, **kwargs: fake_processor,
    )
    monkeypatch.setattr(
        SharedTensorContainer,
        "from_tensor",
        classmethod(lambda cls, tensor: SimpleNamespace(dump_to_dict=lambda: next(export_iter))),
    )
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        classmethod(
            lambda cls, handle: release_counts.__setitem__(
                id(handle), release_counts.get(id(handle), 0) + 1
            )
        ),
    )

    scalar_ctx = DisaggregatedParams(request_type="context_only")
    prompt_a = {"prompt": "video prompt", "multi_modal_data": {"image": [object()]}}
    prompt_b = {"prompt_token_ids": list(range(30))}

    with patch(
        "tensorrt_llm.llmapi.llm.RequestOutput._from_generation_result",
        side_effect=lambda r, *a, **k: r,
    ):
        with pytest.raises(ValueError, match="too long"):
            llm.generate([prompt_a, prompt_b], disaggregated_params=scalar_ctx, use_tqdm=False)

    assert len(queued) == 1
    assert scalar_ctx.mrope_position_ids_handle is None
    assert scalar_ctx.mrope_position_deltas_handle is None
    # Request B's rejection must not release Request A's queued mRoPE handles, and
    # Request A's submitted disaggregated_params carries the propagated mRoPE handles.
    assert release_counts == {id(h): 0 for h in exported_handles}
    queued_disagg = queued[0]["disaggregated_params"]
    assert queued_disagg is not scalar_ctx
    assert queued_disagg.mrope_position_ids_handle is exported_handles[0]
    assert queued_disagg.mrope_position_deltas_handle is exported_handles[1]
    queued_params = queued[0]["multimodal_params"]
    assert (
        queued_params.multimodal_data["mrope_config"]["mrope_position_ids"] is exported_handles[0]
    )
    assert (
        queued_params.multimodal_data["mrope_config"]["mrope_position_deltas"]
        is exported_handles[1]
    )
    queued_params.release_handles()
    assert release_counts == {id(h): 1 for h in exported_handles}

    # Repeated object references in a list or tuple stay isolated for the same reason.
    for container in (list, tuple):
        queued.clear()
        seq_handles = [
            export([3, 1, len(token_ids)], f"{container.__name__}_ids"),
            export([1, 1], f"{container.__name__}_deltas"),
        ]
        export_iter = iter(seq_handles)
        for h in seq_handles:
            release_counts[id(h)] = 0
        shared_ctx = DisaggregatedParams(request_type="context_only")
        with patch(
            "tensorrt_llm.llmapi.llm.RequestOutput._from_generation_result",
            side_effect=lambda r, *a, **k: r,
        ):
            with pytest.raises(ValueError, match="too long"):
                llm.generate(
                    [prompt_a, prompt_b],
                    disaggregated_params=container([shared_ctx, shared_ctx]),
                    use_tqdm=False,
                )
        assert len(queued) == 1
        assert shared_ctx.mrope_position_ids_handle is None
        assert shared_ctx.mrope_position_deltas_handle is None
        assert queued[0]["disaggregated_params"].mrope_position_ids_handle is seq_handles[0]
        assert queued[0]["disaggregated_params"].mrope_position_deltas_handle is seq_handles[1]
        assert [release_counts[id(h)] for h in seq_handles] == [0, 0]
        queued[0]["multimodal_params"].release_handles()
        assert [release_counts[id(h)] for h in seq_handles] == [1, 1]

    # Aligned tuple dispatches each DisaggregatedParams to its matching prompt in order.
    queued.clear()
    distinct_a = DisaggregatedParams(request_type="context_only", disagg_request_id=11)
    distinct_b = DisaggregatedParams(request_type="context_only", disagg_request_id=22)
    with patch(
        "tensorrt_llm.llmapi.llm.RequestOutput._from_generation_result",
        side_effect=lambda r, *a, **k: r,
    ):
        llm.generate(
            [{"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [3, 4]}],
            disaggregated_params=(distinct_a, distinct_b),
            use_tqdm=False,
        )
    assert [entry["disaggregated_params"] for entry in queued] == [distinct_a, distinct_b]

    # Public preprocess() followed by generate_async() keeps the caller's empty
    # context params unchanged and propagates the prepared mRoPE handles on a copy.
    queued.clear()
    prep_handles = [
        export([3, 1, len(token_ids)], "prep_ids"),
        export([1, 1], "prep_deltas"),
    ]
    export_iter = iter(prep_handles)
    prep_ctx = DisaggregatedParams(request_type="context_only")
    prepared = llm.preprocess(prompt_a, disaggregated_params=prep_ctx)
    assert prep_ctx.mrope_position_ids_handle is None
    assert prep_ctx.mrope_position_deltas_handle is None
    with patch(
        "tensorrt_llm.llmapi.llm.RequestOutput._from_generation_result",
        side_effect=lambda r, *a, **k: r,
    ):
        llm.generate_async(prepared, disaggregated_params=prep_ctx)
    assert len(queued) == 1
    assert prep_ctx.mrope_position_ids_handle is None
    assert prep_ctx.mrope_position_deltas_handle is None
    submitted_prep = queued[0]["disaggregated_params"]
    assert submitted_prep is not prep_ctx
    assert submitted_prep.mrope_position_ids_handle is prep_handles[0]
    assert submitted_prep.mrope_position_deltas_handle is prep_handles[1]

    # Broadcasting a scalar carrying IPC handles or passing a mismatched sequence length
    # is rejected before submitting any prompt.
    queued.clear()
    shared_embed = export([4, 16], "shared_embed")
    populated = DisaggregatedParams(
        request_type="context_and_generation",
        multimodal_embedding_handles=[shared_embed],
        multimodal_hashes=[[1] * 8],
    )
    for bad_params, pattern in [
        (populated, "one DisaggregatedParams per prompt"),
        ([distinct_a], "does not match number of prompts"),
        ([distinct_a, distinct_b, distinct_a], "does not match number of prompts"),
        ((distinct_a,), "does not match number of prompts"),
        ((distinct_a, distinct_b, distinct_a), "does not match number of prompts"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            llm.generate([prompt_a, prompt_b], disaggregated_params=bad_params, use_tqdm=False)
    assert queued == []
    assert release_counts.get(id(shared_embed), 0) == 0
