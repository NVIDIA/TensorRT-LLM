# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Precomputed image / video embeddings for the Qwen-VL family (CPU)."""

import re
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import torch

from tensorrt_llm._torch.models.modeling_qwen2vl import (
    Qwen2_5_VLModel,
    Qwen2_5VLInputProcessorBase,
    _qwen_vision_groups,
)
from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLInputProcessorBase, Qwen3VLModelBase
from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only

_VISION_START = 151652
_VISION_END = 151653
_IMAGE_PAD = 151655
_VIDEO_PAD = 151656
_SPECIAL_IDS = {
    "<|vision_start|>": _VISION_START,
    "<|vision_end|>": _VISION_END,
    "<|image_pad|>": _IMAGE_PAD,
    "<|video_pad|>": _VIDEO_PAD,
}
_HIDDEN = 8


class _FakeTokenizer:
    """Maps special tokens to their ids, each timestamp to one id, other text to 7."""

    _PIECE_RE = re.compile(r"<\|[a-z_]+\|>|<[0-9.]+ seconds>|[^<]+")

    def __call__(self, text: str, return_tensors: str = None) -> SimpleNamespace:
        """Tokenize ``text`` into a [1, n] id tensor."""
        ids = [self.piece_id(piece) for piece in self._PIECE_RE.findall(text)]
        return SimpleNamespace(input_ids=torch.tensor([ids]))

    def convert_tokens_to_ids(self, token: str) -> int:
        """Id of one special token."""
        return _SPECIAL_IDS[token]

    def decode(self, ids: list) -> str:
        """Inverse of the special-token mapping, enough for token-id prompts."""
        inverse = {v: k for k, v in _SPECIAL_IDS.items()}
        return "".join(inverse.get(i, "x") for i in ids)

    @staticmethod
    def piece_id(piece: str) -> int:
        """Id of one piece."""
        if piece in _SPECIAL_IDS:
            return _SPECIAL_IDS[piece]
        match = re.fullmatch(r"<([0-9.]+) seconds>", piece)
        if match:
            return 1000 + round(float(match.group(1)) * 10)
        return 7


def _make_processor(
    cls: type, deepstack_levels: int = 0, tokens_per_second: Optional[float] = None
) -> Any:
    """Bare processor with a minimal Qwen config and the fake tokenizer."""
    processor = object.__new__(cls)
    vision_config = SimpleNamespace(
        spatial_merge_size=2,
        temporal_patch_size=2,
        deepstack_visual_indexes=list(range(deepstack_levels)),
    )
    if tokens_per_second is not None:
        vision_config.tokens_per_second = tokens_per_second
    processor._config = SimpleNamespace(
        image_token_id=_IMAGE_PAD,
        video_token_id=_VIDEO_PAD,
        vision_start_token_id=_VISION_START,
        vision_end_token_id=_VISION_END,
        text_config=SimpleNamespace(
            hidden_size=_HIDDEN, vocab_size=200000, max_position_embeddings=128000
        ),
        vision_config=vision_config,
    )
    processor._processor = SimpleNamespace()
    processor._tokenizer = _FakeTokenizer()
    return processor


def _attach(
    processor: Any, prompt: Any, embeddings: dict, **extra: Any
) -> tuple[list[int], MultimodalParams]:
    """Run the public attach hook and wrap the result as executor params."""
    tokens, extra_inputs = processor.attach_multimodal_embeddings(
        {"prompt": prompt, **extra}, embeddings, SamplingParams()
    )
    return tokens, MultimodalParams(**extra_inputs)


def _video(t: int, h: int, w: int, width: int = _HIDDEN, seed: int = 0, **meta: Any) -> dict:
    rows = t * (h // 2) * (w // 2)
    generator = torch.Generator().manual_seed(seed)
    return {
        "mm_embeddings": torch.randn(rows, width, generator=generator),
        "video_grid_thw": [t, h, w],
        **meta,
    }


def test_qwen3_video_prompt_has_per_frame_timestamps_and_runs() -> None:
    processor = _make_processor(Qwen3VLInputProcessorBase)
    video = _video(2, 4, 2, video_timestamps=[0.25, 1.25])
    tokens, params = _attach(
        processor, "a<|vision_start|><|video_pad|><|vision_end|>b", {"video": [video]}
    )

    frame = [_VISION_START, _VIDEO_PAD, _VIDEO_PAD, _VISION_END]
    # HF rounds timestamps with "{:.1f}".
    assert tokens == [7, 1002, *frame, 1012, *frame, 7]
    mm_input = params.multimodal_input
    assert mm_input is not None
    assert mm_input.multimodal_positions == [3]
    assert mm_input.multimodal_lengths == [4]
    assert mm_input.multimodal_run_positions == [3, 8]
    assert mm_input.multimodal_run_lengths == [2, 2]
    assert params.get_item_layout() == ((("video", 0),), (4,))
    assert params.multimodal_data["multimodal_embedding"][0] is video["mm_embeddings"]
    # Qwen3 MRoPE: each frame is a (1, h=2, w=1) block placed after its timestamp
    # and vision-start text tokens; text resumes at the block maximum + 1.
    expected = [
        [0, 1, 2, 3, 3, 5, 6, 7, 8, 8, 10, 11],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        [0, 1, 2, 3, 3, 5, 6, 7, 8, 8, 10, 11],
    ]
    mrope = params.multimodal_data["mrope_config"]
    assert mrope["mrope_position_ids"][:, 0, :].tolist() == expected
    assert mrope["mrope_position_deltas"].tolist() == [[0]]


@pytest.mark.parametrize(
    "meta",
    [
        {"fps": 29.97, "frames_indices": [0, 7, 15, 22, 30]},  # odd count: HF pads the last
        {"fps": 1.0, "frames_indices": [0, 1, 1_000_001, 1_000_001]},
        {"video_timestamps": torch.tensor([0.25, 1.25], dtype=torch.float64)},
        {"video_timestamps": torch.tensor([0, 1])},
    ],
)
def test_qwen3_timestamp_markers_match_hf(meta: dict) -> None:
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    if "frames_indices" in meta:
        expected = Qwen3VLProcessor._calculate_timestamps(
            None, list(meta["frames_indices"]), meta["fps"], 2
        )
    else:
        expected = meta["video_timestamps"].tolist()
    processor = _make_processor(Qwen3VLInputProcessorBase)
    tokens, _ = _attach_framed_video(processor, _video(len(expected), 4, 2, **meta))
    markers = [t for t in tokens if t not in _SPECIAL_IDS.values() and t != 7]
    assert markers == [_FakeTokenizer.piece_id(f"<{t:.1f} seconds>") for t in expected]


def test_mixed_image_and_video_follow_prompt_order() -> None:
    processor = _make_processor(Qwen3VLInputProcessorBase, deepstack_levels=1)
    width = 2 * _HIDDEN
    image = {"mm_embeddings": torch.ones(2, width), "image_grid_thw": [1, 2, 4]}
    video = _video(1, 2, 2, width=width, video_timestamps=[0.0])
    prompt = (
        "<|vision_start|><|video_pad|><|vision_end|>x<|vision_start|><|image_pad|><|vision_end|>"
    )
    tokens, params = _attach(processor, prompt, {"image": [image], "video": [video]})

    assert tokens == [
        1000,
        _VISION_START,
        _VIDEO_PAD,
        _VISION_END,
        7,
        _VISION_START,
        _IMAGE_PAD,
        _IMAGE_PAD,
        _VISION_END,
    ]
    assert params.get_item_layout() == ((("video", 0), ("image", 0)), (1, 2))
    assert params.multimodal_input is not None
    assert params.multimodal_input.multimodal_positions == [2, 6]
    embeddings = params.multimodal_data["multimodal_embedding"]
    assert embeddings[0] is video["mm_embeddings"] and embeddings[1] is image["mm_embeddings"]


def test_qwen3_5_config_takes_hidden_size_rows() -> None:
    """Qwen3.5 vision configs have no deepstack levels, so rows are hidden-size wide."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

    config = Qwen3_5Config(
        text_config={"hidden_size": _HIDDEN, "vocab_size": 200000},
        vision_config={"out_hidden_size": _HIDDEN},
        image_token_id=_IMAGE_PAD,
        video_token_id=_VIDEO_PAD,
        vision_start_token_id=_VISION_START,
        vision_end_token_id=_VISION_END,
    )
    assert getattr(config.vision_config, "deepstack_visual_indexes", None) is None
    processor = _make_processor(Qwen3VLInputProcessorBase)
    processor._config = config
    prompt = "<|vision_start|><|image_pad|><|vision_end|>"
    image = {"mm_embeddings": torch.ones(2, _HIDDEN), "image_grid_thw": [1, 2, 4]}
    tokens, _ = _attach(processor, prompt, {"image": [image]})
    assert tokens.count(_IMAGE_PAD) == 2
    wide = {"mm_embeddings": torch.ones(2, 2 * _HIDDEN), "image_grid_thw": [1, 2, 4]}
    with pytest.raises(ValueError, match="width"):
        _attach(processor, prompt, {"image": [wide]})


def test_qwen2_5_video_scales_time_by_second_per_grid() -> None:
    processor = _make_processor(Qwen2_5VLInputProcessorBase, tokens_per_second=2)
    video = _video(2, 2, 2, second_per_grid_ts=2.0)
    tokens, params = _attach(
        processor, "<|vision_start|><|video_pad|><|vision_end|>", {"video": [video]}
    )
    assert tokens == [_VISION_START, _VIDEO_PAD, _VIDEO_PAD, _VISION_END]
    mrope = params.multimodal_data["mrope_config"]["mrope_position_ids"]
    # Temporal index advances by second_per_grid * tokens_per_second = 4 per patch.
    assert mrope[0, 0, 1:3].tolist() == [1, 5]


def _attach_framed_video(processor: Any, video: dict) -> tuple:
    """Attach one framed video."""
    return processor.attach_multimodal_embeddings(
        {"prompt": "<|vision_start|><|video_pad|><|vision_end|>"},
        {"video": [video]},
        SamplingParams(),
    )


_FRAMED_VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
_INVALID_QWEN3 = [
    ({"video": [_video(2, 4, 2)]}, "<|video_pad|>", "timestamps"),
    (
        {"video": [_video(2, 4, 2, video_timestamps=[0.0])]},
        "<|video_pad|>",
        "expected 2 timestamps",
    ),
    (
        {"image": [{"mm_embeddings": torch.ones(4, _HIDDEN), "image_grid_thw": [1, 4, 4]}]},
        "no placeholder",
        "0 image placeholders",
    ),
    (
        {"image": [{"mm_embeddings": torch.ones(4, _HIDDEN), "image_grid_thw": [1, 4, 4]}]},
        "<|vision_start|><|image_pad|><|vision_end|>" * 2,
        "more image",
    ),
    (
        {"image": [{"mm_embeddings": torch.ones(4, _HIDDEN), "image_grid_thw": [1, 4, 4]}]},
        "<|image_pad|>",
        "needs image placeholders framed",
    ),
    ({"image": None}, "<|image_pad|>", "must be a tensor, dict, or a list of them"),
    (
        {"image": [torch.zeros(1, _HIDDEN).expand(64, _HIDDEN)]},
        "<|image_pad|>",
        "self-overlapping view",
    ),
    ({"image": [torch.empty(4, _HIDDEN, device="meta")]}, "<|image_pad|>", "cpu or cuda"),
    (
        {
            "image": [
                {
                    "mm_embeddings": torch.ones(4, _HIDDEN),
                    "image_grid_thw": torch.ones(10**6, dtype=torch.long),
                }
            ]
        },
        "<|image_pad|>",
        "image_grid_thw has 1000000 entries, at most 3",
    ),
    (
        {"video": [_video(2, 4, 2, video_timestamps=torch.tensor([0.25, 0.45]))]},
        "<|video_pad|>",
        "video_timestamps must be float64 or integer, got torch.float32",
    ),
    (
        {"video": [_video(1, 2, 2, fps=1.0, frames_indices=list(range(10**6)))]},
        "<|video_pad|>",
        "frames_indices has 1000000 entries for 1 temporal patches",
    ),
    (
        {"video": [_video(1, 2, 2, video_timestamps=[0.0], fps=None)]},
        "<|video_pad|>",
        r"omit \['fps'\] instead of passing None",
    ),
    (
        {"image": [torch.ones(4, _HIDDEN).to(torch.float8_e4m3fn)]},
        "<|image_pad|>",
        "bfloat16",
    ),
    ({"audio": [torch.ones(4, _HIDDEN)]}, "<|image_pad|>", "Unsupported modalities"),
    (
        {"image": [{"mm_embeddings": torch.ones(4, _HIDDEN), "video_timestamps": [0.0]}]},
        "<|image_pad|>",
        r"unknown keys \['video_timestamps'\]",
    ),
    (
        {
            "video": [
                _video(1, 2, 2, video_timestamps=[0.0]),
                _video(1, 2, 2, video_timestamps=[1.0]),
            ]
        },
        "<|video_pad|>" + _FRAMED_VIDEO,
        "framed",
    ),
    ({"video": [_video(2, 4, 2, video_timestamps=[-1.0, 0.0])]}, _FRAMED_VIDEO, "non-negative"),
    # Each frame time is finite, but their midpoint overflows.
    ({"video": [_video(1, 2, 2, fps=2e-308, frames_indices=[2, 2])]}, _FRAMED_VIDEO, "finite"),
    (
        {"image": [{"mm_embeddings": torch.ones(1, 4, _HIDDEN), "image_grid_thw": [1, 4, 4]}]},
        "<|image_pad|>",
        "must be rank 2",
    ),
    (
        {"video": [_video(1, 2, 2, video_timestamps=[0.0], fps=1.0, frames_indices=[0, 1])]},
        _FRAMED_VIDEO,
        "not both",
    ),
]
_INVALID_QWEN2_5 = [
    ({"video": [_video(2, 2, 2)]}, "<|video_pad|>", "requires 'second_per_grid_ts'"),
    # VideoData's fps is the source rate; Qwen2.5 needs the sampled one.
    ({"video": [_video(2, 2, 2, fps=24.0)]}, "<|video_pad|>", r"unknown keys \['fps'\]"),
    # Zero seconds per grid is valid (one source instant); a negative scale is not.
    ({"video": [_video(2, 2, 2, second_per_grid_ts=-1.0)]}, _FRAMED_VIDEO, "nonnegative"),
    ({"video": [_video(8, 2, 2, second_per_grid_ts=1e9)]}, _FRAMED_VIDEO, "do not fit int32"),
    ({"video": [_video(8, 2, 2, second_per_grid_ts=1e300)]}, _FRAMED_VIDEO, "overflows float32"),
    ({"video": [_video(2, 2, 2, second_per_grid_ts=1.0)]}, "<|video_pad|>", "framed"),
    (
        {"video": [_video(2, 2, 2, second_per_grid_ts=1.0)]},
        _FRAMED_VIDEO + "<|vision_start|>",
        "ends with <\\|vision_start\\|>",
    ),
]


@pytest.mark.parametrize(
    "cls, embeddings, prompt, match",
    [(Qwen3VLInputProcessorBase, *row) for row in _INVALID_QWEN3]
    + [(Qwen2_5VLInputProcessorBase, *row) for row in _INVALID_QWEN2_5],
)
def test_invalid_embeddings_are_rejected(
    cls: type, embeddings: dict, prompt: str, match: str
) -> None:
    processor = _make_processor(cls, tokens_per_second=2)
    with pytest.raises((ValueError, TypeError), match=match):
        _attach(processor, prompt, embeddings)


def _hashes(
    processor: Any, prompt: Any, embeddings: dict, **extra: Any
) -> tuple[list[int], list[list[int]]]:
    """Prompt tokens and per-item cache keys of one attached request."""
    tokens, params = _attach(processor, prompt, embeddings, **extra)
    assert params.multimodal_input is not None
    return tokens, params.multimodal_input.multimodal_hashes


def test_position_metadata_joins_the_cache_key() -> None:
    """Same rows and prompt tokens but different video timing never share KV."""
    rows = torch.ones(4, _HIDDEN)
    video = "<|vision_start|><|video_pad|><|vision_end|>"
    qwen2_5 = _make_processor(Qwen2_5VLInputProcessorBase, tokens_per_second=2)

    def clip(**timing: float | list[float]) -> dict:
        return {"video": [{"mm_embeddings": rows, "video_grid_thw": [2, 2, 4], **timing}]}

    slow = _hashes(qwen2_5, video, clip(second_per_grid_ts=2.0))
    fast = _hashes(qwen2_5, video, clip(second_per_grid_ts=1.0))
    assert slow[0] == fast[0]
    assert slow[1] != fast[1]


@pytest.mark.parametrize("fits", [True, False])
@pytest.mark.parametrize(
    "processor_cls, model_cls, video",
    [
        # Two temporal patches 100,000 s apart: the prompt's last position is
        # 200,002, far inside int32 and past the processor's 128,000 table.
        (Qwen2_5VLInputProcessorBase, Qwen2_5_VLModel, _video(2, 2, 2, second_per_grid_ts=1e5)),
        (Qwen3VLInputProcessorBase, Qwen3VLModelBase, _video(2, 2, 2, video_timestamps=[0, 1])),
    ],
)
def test_prompt_positions_past_the_engine_rotary_table_are_rejected_at_admission(
    processor_cls: type, model_cls: type, video: dict, fits: bool
) -> None:
    processor = _make_processor(processor_cls, tokens_per_second=2)
    _, params = _attach(processor, _FRAMED_VIDEO, {"video": [video]})
    mm_data = params.multimodal_data
    highest = int(mm_data["mrope_config"]["mrope_position_ids"].max())
    # The engine's table (sized by model_kwargs) bounds the positions, not the
    # processor's checkpoint config.
    model = object.__new__(model_cls)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        text_config=SimpleNamespace(max_position_embeddings=highest + 1 if fits else highest)
    )
    request = SimpleNamespace(is_generation_only_request=False, py_multimodal_data=mm_data)
    if fits:
        model.validate_request(request)
        return
    with pytest.raises(ValueError, match=f"\\[0, {highest}\\] of the prompt are outside"):
        model.validate_request(request)
    # Its prefill worker checked a generation-only request.
    request.is_generation_only_request = True
    model.validate_request(request)


def test_embeddings_without_a_local_encoder_or_handoff_are_rejected_at_admission() -> None:
    model = object.__new__(Qwen3VLModelBase)
    torch.nn.Module.__init__(model)
    model.mm_encoder = None
    embeddings = {"multimodal_embedding": [torch.ones(4, _HIDDEN)]}
    with pytest.raises(ValueError, match="disable_mm_encoder"):
        model.validate_multimodal_request_data(embeddings)
    # Models that take encoder handoffs accept them; raw media is untouched.
    model.support_mm_disagg = True
    model.validate_multimodal_request_data(embeddings)
    model.validate_multimodal_request_data({"image": {}})
    # Raw media for declared encoder groups keeps the inherited length check.
    model.mm_encoder_groups = _qwen_vision_groups(torch.cat)
    with pytest.raises(ValueError, match="per-item output lengths"):
        model.validate_multimodal_request_data({"image": {}})


@pytest.mark.parametrize(
    "own, identity, error",
    [
        ("v1:own", "v1:own", None),
        ("v1:own", "v1:other", "another vision encoder"),
        ("v1:own", "", "another vision encoder"),
        ("v1:own", 7, "must be a string"),
        ("v1:own", None, "must be a string"),
        (None, "v1:other", None),
    ],
    ids=[
        "same_encoder",
        "other_encoder",
        "empty",
        "not_a_string",
        "null",
        "checkpoint_without_identity",
    ],
)
def test_encoder_identity_is_checked_and_left_out_of_the_cache_key(
    own: Optional[str], identity: object, error: Optional[str]
) -> None:
    """An item from another vision encoder is rejected; a matching one attaches as if unstamped.

    A checkpoint without an identity takes any string identity.
    """
    processor = _make_processor(Qwen3VLInputProcessorBase)
    processor.encoder_identity = own
    video = _video(2, 4, 2, video_timestamps=[0.25, 1.25])
    stamped = {"video": [{**video, "encoder_identity": identity}]}
    if error:
        with pytest.raises(ValueError, match=error):
            _attach(processor, _FRAMED_VIDEO, stamped)
        return
    assert _hashes(processor, _FRAMED_VIDEO, stamped) == _hashes(
        processor, _FRAMED_VIDEO, {"video": [video]}
    )
    # The caller's item keeps its identity.
    assert stamped["video"][0]["encoder_identity"] == identity
