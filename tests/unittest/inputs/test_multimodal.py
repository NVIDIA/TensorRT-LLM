# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Tests for MultimodalRuntimeData cumsum math and the flat-mask producer."""

import asyncio
import base64
import copy
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest.mock import patch

import numpy as np
import pytest
import torch
from blake3 import blake3
from PIL import Image

from tensorrt_llm.inputs.media_io import MEDIA_IO_REGISTRY, BaseMediaIO, ImageMediaIO, MediaModality
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalInput,
    MultimodalItemMetadata,
    MultimodalItemPartition,
    MultimodalParams,
    MultimodalRuntimeData,
    _as_cpu_tensor,
    select_multimodal_fields,
)
from tensorrt_llm.inputs.multimodal_data import MEDIA_MODALITIES, AudioData, ImageData, VideoData
from tensorrt_llm.inputs.registry import (
    BaseMultimodalInputProcessor,
    create_input_processor_with_hash,
    maybe_compute_mm_embed_cumsum,
)
from tensorrt_llm.inputs.video import (
    VideoFrameSampler,
    VideoSamplingSpec,
    VideoSource,
    bind_video_frame_plan,
    plan_video_frames,
    prepare_video_inputs,
)

pytestmark = pytest.mark.cpu_only


class _FixedSampler(VideoFrameSampler):
    def __init__(self, indices: list[int]) -> None:
        super().__init__()
        self.indices = indices

    def select(self, *_: object) -> list[int]:
        return self.indices


def test_video_sampling_spec_reads_null_nested_options_as_omitted() -> None:
    flat = VideoSamplingSpec.from_kwargs({"num_frames": 4})
    assert flat == VideoSamplingSpec.from_kwargs({"num_frames": 4, "videos_kwargs": None})
    assert flat == VideoSamplingSpec.from_kwargs({"videos_kwargs": {"num_frames": 4}})
    with pytest.raises(ValueError, match="videos_kwargs must be a mapping"):
        VideoSamplingSpec.from_kwargs({"num_frames": 4, "videos_kwargs": [4]})


def test_null_video_metadata_preserves_attached_source_timing() -> None:
    metadata = {"fps": 30, "total_num_frames": 20, "frames_indices": [0, 5, 10, 15]}
    video = VideoData(np.zeros((4, 2, 2, 3), dtype=np.uint8), metadata=metadata)

    _, omitted = prepare_video_inputs([video], {})
    _, explicit_null = prepare_video_inputs([video], {"video_metadata": None})

    assert explicit_null == omitted
    assert omitted["video_metadata"][0]["frames_indices"] == [0, 5, 10, 15]
    assert omitted["video_metadata"][0]["fps"] == 30


def test_clock_only_video_metadata_keeps_source_indices() -> None:
    indices = np.linspace(0, 299, 10, dtype=int).tolist()
    metadata = {"total_num_frames": 300, "fps": 25.0, "duration": 12.0, "frames_indices": indices}
    video = VideoData(np.zeros((10, 2, 2, 3), dtype=np.uint8), metadata=metadata)
    sampling = SimpleNamespace(do_sample_frames=True)

    frames, prepared = prepare_video_inputs(
        [video], {"video_metadata": {"fps": 30}}, sampling, _FixedSampler([0, 3, 6, 9])
    )

    assert len(frames[0]) == 10
    record = prepared["video_metadata"][0]
    assert (record["total_num_frames"], record["fps"], record["duration"]) == (300, 30, None)
    assert record["frames_indices"] == indices


def test_sparse_video_metadata_without_source_count() -> None:
    metadata = {"fps": 30.0, "frames_indices": [0, 30, 60]}
    video = VideoData(np.zeros((3, 2, 2, 3), dtype=np.uint8), metadata=metadata)

    _, prepared = prepare_video_inputs([video], {})

    record = prepared["video_metadata"][0]
    assert (record["total_num_frames"], record["frames_indices"]) == (61, [0, 30, 60])


def test_predecoded_video_selector_rejects_negative_indices_and_allows_repeats() -> None:
    video = VideoData(np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3), metadata={})
    options = {"num_frames": 2}
    component = SimpleNamespace()
    with pytest.raises(ValueError, match="ordered integers"):
        prepare_video_inputs([video], options, component, _FixedSampler([-1]))

    frames, prepared = prepare_video_inputs([video], options, component, _FixedSampler([0, 0]))
    np.testing.assert_array_equal(frames[0], video.frames[[0, 0]])
    assert prepared["video_metadata"][0]["frames_indices"] == [0, 0]


def _declared_video_rule(model: str) -> tuple[object, VideoFrameSampler]:
    from transformers.models.gemma4.video_processing_gemma4 import Gemma4VideoProcessor
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor

    if model == "glm5-next":
        # The pinned Transformers has no GLM5-Next class. These are its checkpoint values.
        component = SimpleNamespace(do_sample_frames=True, fps=2.0, max_duration=0, max_frames=2048)
        return component, Glm5NextInputProcessor.video_frame_sampler
    component = {
        "qwen2.5": lambda: Qwen2VLVideoProcessor(do_sample_frames=True),
        "qwen3": Qwen3VLVideoProcessor,
        "gemma4": Gemma4VideoProcessor,
    }[model]()
    return component, VideoFrameSampler()


@pytest.mark.parametrize("model", ["qwen2.5", "qwen3", "gemma4", "glm5-next"])
def test_encoded_and_decoded_videos_share_one_frame_plan(model: str) -> None:
    from transformers.video_utils import VideoMetadata

    component, sampler = _declared_video_rule(model)
    select = bind_video_frame_plan(component, sampler, VideoSamplingSpec())
    assert select is not None
    # A complete decoded clip delivers the frames that the loader decodes from the file,
    # also when its record has only the FPS.
    indices = select(90, 30.0, 90)
    full = {"total_num_frames": 90, "fps": 30.0, "duration": 3.0, "frames_indices": [*range(90)]}
    for record in (full, {"fps": 30.0}):
        clip = VideoData(np.arange(90, dtype=np.uint8).reshape(90, 1, 1, 1), record)
        frames, prepared = prepare_video_inputs([clip], {}, component, sampler)
        assert prepared["video_metadata"][0]["frames_indices"] == indices
        assert frames[0].reshape(-1).tolist() == indices
    # A rate needs the source clock. A clip without one keeps its frames, unless the HF rule
    # has a default clock (Qwen3-VL assumes 24 FPS).
    clip = VideoData(np.zeros((90, 1, 1, 1), np.uint8), {})
    _, prepared = prepare_video_inputs([clip], {"fps": 2}, component, sampler)
    assert (len(prepared["video_metadata"][0]["frames_indices"]) == 90) == (model != "qwen3")
    if model in ("qwen3", "gemma4"):
        # The checkpoint target gives HF's own frames. Qwen2-VL's HF rule has no default target.
        source = VideoMetadata(total_num_frames=90, fps=30.0)
        assert indices == component.sample_frames(source).tolist()
    # The cap bounds a forged source count, at a cost that follows the selected frames.
    indices = select(np.iinfo(np.int32).max, 30.0, 8)
    assert 0 < len(indices) <= 8 and indices == sorted(indices)
    if model != "qwen3":
        # A rate whose frame count is past the float range stops at the cap. Qwen3-VL's HF
        # rule converts that count itself.
        top = VideoSamplingSpec(fps=sys.float_info.max)
        assert len(bind_video_frame_plan(component, sampler, top)(90, 30.0, 8)) == 8
    # With sampling off, the loader keeps its uniform schedule.
    off = VideoSamplingSpec(do_sample_frames=False)
    assert bind_video_frame_plan(component, sampler, off) is None
    uniform = np.linspace(0, 89, 10, dtype=int).tolist()
    assert plan_video_frames(component, sampler, off, VideoSource(90, 30.0), 10) == uniform


@pytest.mark.parametrize("target", [{"num_frames": 6}, {"fps": 1}])
@pytest.mark.parametrize("nested", [False, True])
def test_sparse_video_target_preserves_source_timing(target: dict, nested: bool) -> None:
    component, sampler = _declared_video_rule("qwen3")
    indices = [0, 5, 16, 29, 41, 55, 60, 72, 83, 99, 107, 119]
    record = {"total_num_frames": 120, "fps": 20, "frames_indices": indices}
    clip = VideoData(np.arange(12).reshape(12, 1, 1, 1), record)
    options = {"videos_kwargs": target} if nested else target

    frames, prepared = prepare_video_inputs([clip], options, component, sampler)

    scope = prepared["videos_kwargs"] if nested else prepared
    assert scope["do_sample_frames"] is False
    positions = [0, 2, 4, 7, 9, 11]
    assert frames[0].reshape(-1).tolist() == positions
    metadata = scope["video_metadata"][0]
    assert metadata["frames_indices"] == [indices[i] for i in positions]
    assert (metadata["total_num_frames"], metadata["fps"]) == (120, 20)
    assert clip.metadata["frames_indices"] == indices


@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, 768),
        ({"max_frames": 8}, 8),
        ({"max_frames": 800}, 800),
        ({"do_sample_frames": False, "num_frames": 8}, 800),
    ],
)
def test_long_sparse_video_frame_cap(options: dict, expected: int) -> None:
    component, sampler = _declared_video_rule("qwen3")
    indices = list(range(0, 16000, 20))
    record = {"total_num_frames": 16000, "fps": 20, "frames_indices": indices}
    clip = VideoData(torch.arange(800).reshape(800, 1, 1, 1), record)

    frames, prepared = prepare_video_inputs([clip], options, component, sampler)

    positions = np.linspace(0, 799, expected).round().astype(int).tolist()
    assert frames[0].flatten().tolist() == positions
    assert prepared["video_metadata"][0]["frames_indices"] == [indices[i] for i in positions]


@pytest.mark.parametrize("options, expected", [({}, 8), ({"fps": 3}, 12)])
def test_truncated_prefix_uses_only_delivered_duration(options: dict, expected: int) -> None:
    component, sampler = _declared_video_rule("qwen3")
    record = {"total_num_frames": 600, "duration": 30, "frames_indices": list(range(80))}
    clip = VideoData(np.arange(80).reshape(80, 1, 1, 1), record)

    frames, prepared = prepare_video_inputs([clip], options, component, sampler)

    positions = np.linspace(0, 79, expected).round().astype(int).tolist()
    assert frames[0].reshape(-1).tolist() == positions
    metadata = prepared["video_metadata"][0]
    assert metadata["frames_indices"] == positions
    assert (metadata["total_num_frames"], metadata["fps"], metadata["duration"]) == (600, 20, 30)


def test_mixed_decoded_clips_plan_each_timeline_separately() -> None:
    component, sampler = _declared_video_rule("qwen3")
    record = {"total_num_frames": 600, "fps": 20}
    pixels = [torch.tensor(i) for i in range(80)]
    sparse = VideoData(pixels[:10], {**record, "frames_indices": list(range(0, 600, 60))})
    prefix = VideoData(pixels[:40], {**record, "frames_indices": list(range(40))})
    legacy = VideoData(pixels, record)

    frames, prepared = prepare_video_inputs([sparse, prefix, legacy], {}, component, sampler)

    assert frames[0] is sparse.frames and frames[2] is legacy.frames
    assert [int(frame) for frame in frames[1]] == [0, 13, 26, 39]
    assert prepared["video_metadata"][0]["frames_indices"] == sparse.metadata["frames_indices"]
    assert prepared["video_metadata"][1]["frames_indices"] == [0, 13, 26, 39]


@pytest.mark.parametrize("total, fps", [(48, 30), (90, 24)])
def test_sparse_clip_keeps_loader_selection_and_padding(total: int, fps: int) -> None:
    component, sampler = _declared_video_rule("glm5-next")
    select = bind_video_frame_plan(component, sampler, VideoSamplingSpec(fps=3))
    assert select is not None
    indices = select(total, fps, 32)
    record = {"total_num_frames": total, "fps": fps, "frames_indices": indices}
    clip = VideoData(np.array(indices).reshape(-1, 1, 1, 1), record)

    frames, prepared = prepare_video_inputs([clip], {"fps": 3}, component, sampler)

    assert frames[0] is clip.frames
    assert prepared["video_metadata"][0]["frames_indices"] == indices


def test_float_step_rule_keeps_its_own_frame_count() -> None:
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

    # HF's Qwen2-VL rule steps through the source in floats and can emit the source end as
    # one frame more than it counted: 14 frames of 230 at 30 FPS for a 2 FPS target.
    component, sampler = Qwen2VLVideoProcessor(), VideoFrameSampler()
    expected = [0, 16, 32, 49, 65, 82, 98, 115, 131, 147, 164, 180, 197, 213]
    select = bind_video_frame_plan(component, sampler, VideoSamplingSpec(fps=2))
    assert select(230, 30.0, 64) == expected
    clip = VideoData(np.zeros((230, 1, 1, 1), np.uint8), {"fps": 30.0})
    _, prepared = prepare_video_inputs([clip], {"fps": 2}, component, sampler)
    assert prepared["video_metadata"][0]["frames_indices"] == expected


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize(
    "indices,is_view",
    [
        ([0, 1], True),
        ([2, 0], False),
        ([1, 1, 0], False),
        ([], True),
        ([-2, -1], True),
        ([2], True),
    ],
)
def test_batched_item_partition_selects_items_and_preserves_views(
    axis: int, indices: list[int], is_view: bool
) -> None:
    values = torch.arange(9).reshape(3, 3)
    selected = MultimodalItemPartition(item_axis=axis).select(values, indices)
    expected = values[indices] if axis == 0 else values[:, indices]

    torch.testing.assert_close(selected, expected)
    shares_storage = selected.untyped_storage().data_ptr() == values.untyped_storage().data_ptr()
    assert shares_storage is is_view


@pytest.mark.parametrize("targeted", [False, True])
def test_audio_geometry_stays_on_cpu_during_nested_device_staging(targeted: bool) -> None:
    audio = {
        "input_audio_features": torch.zeros(3, 4, 2),
        "audio_num_clips": torch.tensor([2, 1]),
        "audio_output_lengths": torch.tensor([4, 2, 3]),
    }
    params = MultimodalParams(multimodal_data={"video": {"audio": audio}})
    targets = [f"video.audio.{name}" for name in audio] if targeted else None

    params.to_device("multimodal_data", "meta", target_keywords=targets)

    staged = params.multimodal_data["video"]["audio"]
    assert staged["input_audio_features"].device.type == "meta"
    for name in ("audio_num_clips", "audio_output_lengths"):
        assert staged[name] is audio[name]
        assert staged[name].device.type == "cpu"


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize(
    ("indices", "is_view"),
    [
        ([2, 0], False),
        ([1, 2], True),
        ([1, 1, 0], False),
        ([], True),
        ([-1], True),
        ([-2, -1], True),
        ([-1, 0], False),
    ],
)
def test_item_partition_selects_packed_items_and_preserves_contiguous_views(
    axis: int, indices: list[int], is_view: bool
) -> None:
    values = torch.arange(12).reshape(6, 2)
    if axis != 0:
        values = values.T
    layout = MultimodalItemPartition(item_axis=axis, item_lengths=(2, 3, 1))

    selected = layout.select(values, indices)

    items = torch.split(values, (2, 3, 1), dim=axis)
    expected = (
        torch.cat([items[i] for i in indices], dim=axis) if indices else values.narrow(axis, 0, 0)
    )
    torch.testing.assert_close(selected, expected)
    if is_view:
        assert selected.untyped_storage().data_ptr() == values.untyped_storage().data_ptr()
    else:
        assert selected.untyped_storage().data_ptr() != values.untyped_storage().data_ptr()


@pytest.mark.parametrize("sequence_type", [list, tuple])
def test_field_layout_selects_item_sequences(sequence_type) -> None:
    values = sequence_type(["a", "b", "c"])
    assert MultimodalItemPartition().select(values, [2, 0]) == sequence_type(["c", "a"])


def test_field_layout_keeps_shared_and_unlisted_values_even_when_sizes_match() -> None:
    shared = torch.arange(3)
    unlisted = ["a", "b", "c"]
    data = {
        "frames": torch.arange(6).reshape(3, 2),
        "shared": shared,
        "other": unlisted,
        "nullable_mask": None,
    }

    selected = select_multimodal_fields(
        data,
        {
            "frames": MultimodalItemPartition(),
            "shared": MultimodalItemPartition(item_axis=None),
            "optional_mask": MultimodalItemPartition(),
            "nullable_mask": MultimodalItemPartition(),
        },
        [2, 0],
    )

    torch.testing.assert_close(selected["frames"], data["frames"][[2, 0]])
    assert selected["shared"] is shared
    assert selected["other"] is unlisted
    assert "optional_mask" not in selected
    assert selected["nullable_mask"] is None
    assert data["frames"].shape == (3, 2)


def test_packed_field_layout_rejects_inconsistent_lengths() -> None:
    with pytest.raises(ValueError, match="Packed field size"):
        MultimodalItemPartition(item_lengths=(2, 3)).select(torch.zeros(4, 2), [0])


@pytest.mark.parametrize("index", [-4, 3])
@pytest.mark.parametrize("packed", [False, True])
def test_item_partition_rejects_out_of_bounds_indices(index: int, packed: bool) -> None:
    lengths = (2, 3, 1) if packed else None
    values = torch.zeros(6 if packed else 3, 2)
    with pytest.raises(IndexError):
        MultimodalItemPartition(item_lengths=lengths).select(values, [index])


def test_media_modalities_match_io_and_validation_contract() -> None:
    assert MEDIA_MODALITIES == get_args(MediaModality) == ("image", "video", "audio")
    assert set(MEDIA_MODALITIES) == set(MEDIA_IO_REGISTRY)


class _KwargsHashFakeProcessor(SimpleNamespace, BaseMultimodalInputProcessor):
    processor = config = tokenizer = dtype = None

    def call_with_text_prompt(self, inputs, sampling_params):
        return [10, 101, 102, 20], {"multimodal_data": {"image": {}}}

    def get_vocab_size(self):
        return 100

    def get_mm_token_ids(self):
        return None

    def get_mm_special_token_ids(self):
        return None


class _ItemMetadataFakeProcessor(_KwargsHashFakeProcessor):
    def __init__(self, existing_embedding_lengths):
        self.existing_embedding_lengths = existing_embedding_lengths

    def __call__(self, inputs, sampling_params):
        return [101, 102], {
            "multimodal_data": {
                "image": {},
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                    [("image", i) for i in range(len(self.existing_embedding_lengths))],
                    output_embedding_lengths=self.existing_embedding_lengths,
                ),
            }
        }

    def get_mm_item_metadata(self, prompt_token_ids, multimodal_data, mm_item_order=None):
        assert prompt_token_ids == [101, 102]
        assert "image" in multimodal_data
        return MultimodalItemMetadata(
            item_refs=[("image", 0)],
            encoder_token_lengths=[4],
            output_embedding_lengths=[2],
        )


@pytest.mark.parametrize("async_builder", [False, True])
def test_prompt_builder_hashes_current_image(tmp_path, async_builder):
    from tensorrt_llm.inputs.utils import (
        async_build_multimodal_prompt,
        default_multimodal_input_loader,
    )

    path = tmp_path / "image.png"
    Image.new("RGB", (3, 2), (11, 22, 33)).save(path)
    common = dict(tokenizer=None, model_type="llava_llama", media=[str(path)])
    if async_builder:
        with (
            ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool,
            BaseMediaIO.use_executor(pool),
        ):
            request = asyncio.run(
                async_build_multimodal_prompt(**common, processor=None, prompt="describe")
            )
    else:
        (request,) = default_multimodal_input_loader(
            **common, model_dir="", modality="image", prompts=["describe"]
        )
    process = create_input_processor_with_hash(_ItemMetadataFakeProcessor([2]))
    image = request["multi_modal_data"]["image"][0]
    assert isinstance(image, Image.Image)
    _, first = process(request, None)
    image.putpixel((0, 0), (11, 22, 99))
    _, second = process(request, None)
    assert (
        first["multimodal_input"].multimodal_hashes != second["multimodal_input"].multimodal_hashes
    )


def test_uuid_count_is_checked_before_processing(mocker):
    preprocess = mocker.spy(_ItemMetadataFakeProcessor, "__call__")
    process = create_input_processor_with_hash(_ItemMetadataFakeProcessor([2]))
    inputs = {
        "prompt": "Describe the image.",
        "multi_modal_data": {"image": [Image.new("RGB", (2, 2))]},
        "multi_modal_uuids": {"image": ["first", "second"]},
    }
    with pytest.raises(ValueError, match="UUID list length.*doesn't match.*image"):
        process(inputs, None)
    preprocess.assert_not_called()

    inputs["multi_modal_uuids"] = {"image": ["first"]}
    ids, extra = process(inputs, None)
    preprocess.assert_called_once()
    assert ids == [101, 102] and extra["multimodal_data"]
    assert extra["multimodal_input"].multimodal_uuids == ["first"]


@pytest.mark.parametrize(
    "modality,batch",
    [
        ("video", np.arange(96, dtype=np.uint8).reshape(2, 2, 2, 4, 3)),
        ("audio", np.linspace(-1, 1, 16, dtype=np.float32).reshape(2, 8)),
    ],
)
def test_batch_array_of_clips_is_keyed_per_clip(modality: str, batch: np.ndarray) -> None:
    class Processor(_KwargsHashFakeProcessor):
        def __call__(self, inputs: dict, sampling_params: object) -> tuple[list[int], dict]:
            # Processors read the payload clip by clip.
            refs = [(modality, i) for i, _ in enumerate(inputs["multi_modal_data"][modality])]
            metadata = MultimodalItemMetadata(refs, output_embedding_lengths=[1] * len(refs))
            return [10, 101, 20, 102, 30], {
                "multimodal_data": {modality: {}, MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata}
            }

    process = create_input_processor_with_hash(Processor())

    def identity(clips: object) -> tuple:
        inputs = {
            "prompt": "unused",
            "multi_modal_data": {modality: clips},
            "multi_modal_uuids": {modality: ["first", "second"]},
        }
        items = process(inputs, None)[1]["multimodal_input"]
        return items.multimodal_hashes, items.multimodal_uuids, items.multimodal_positions

    hashes, uuids, positions = identity(batch)
    assert (hashes, uuids, positions) == identity(list(batch))
    assert hashes[0] != hashes[1] and uuids == ["first", "second"] and positions == [1, 3]


def test_whisper_request_returns_encoder_features_without_decoder_identity(mocker):
    from tensorrt_llm._torch.models.modeling_whisper import WhisperInputProcessor
    from tensorrt_llm.llmapi.llm import BaseLLM
    from tensorrt_llm.sampling_params import SamplingParams

    processor = WhisperInputProcessor.__new__(WhisperInputProcessor)
    processor.config = SimpleNamespace(max_target_positions=448)
    processor._decoder_prompt = [50258, 50259, 50359, 50363]
    processor.sampling_rate = 16000
    processor.n_samples = 4
    processor.encoder_output_len = 2
    samples = np.array([0.25, -0.5], dtype=np.float32)
    request = {"prompt": "", "multi_modal_data": {"audio": [(samples, 16000)]}}

    llm = mocker.Mock(spec=BaseLLM)
    llm.args = SimpleNamespace(
        disable_mm_encoder=False, kv_cache_config=SimpleNamespace(enable_block_reuse=True)
    )
    llm.input_processor = processor
    llm._copy_prompt_inputs.side_effect = BaseLLM._copy_prompt_inputs
    llm._is_encoder_decoder_model.return_value = True

    ids, _, params, encoder_ids = BaseLLM._preprocess(llm, request, SamplingParams(max_tokens=1))

    assert ids == processor._decoder_prompt
    assert params is not None and params.multimodal_data is not None
    assert encoder_ids is None and params.multimodal_input is None
    assert set(params.multimodal_data) == {"audio"}
    params.to_tensor("multimodal_data")
    audio = params.multimodal_data["audio"]
    assert audio["encoder_output_len"] == 2
    torch.testing.assert_close(audio["encoder_input_features"], torch.tensor([[0.25, -0.5, 0, 0]]))


@pytest.mark.parametrize("filename", ["oriented.jpg", "transparent.png"])
def test_raw_image_locator_matches_server_pixels_and_identity(
    tmp_path, filename, mocker, monkeypatch
):
    from tensorrt_llm.inputs import media_io

    path = tmp_path / filename
    if path.suffix == ".jpg":
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees when honoring EXIF orientation.
        Image.new("RGB", (4, 2), (15, 50, 90)).save(path, exif=exif)
    else:
        Image.new("RGBA", (4, 2), (10, 30, 50, 0)).save(path)
    fetch = mocker.spy(media_io, "_safe_read_local_file")
    # The server's image loader returns the image with the digest of its bytes.
    loaded = ImageMediaIO().sourced().load_file(str(path))
    assert isinstance(loaded, ImageData)
    server_image = loaded.image
    assert fetch.call_count == 1

    class Processor(_ItemMetadataFakeProcessor):
        def __call__(self, inputs, sampling_params):
            (image,) = inputs["multi_modal_data"]["image"]
            assert image.mode == "RGB" and image.size == (4, 2)
            np.testing.assert_array_equal(np.asarray(image), np.asarray(server_image))
            return super().__call__(inputs, sampling_params)

    process = create_input_processor_with_hash(Processor([2]))

    def identity(payload):
        _, extra = process({"prompt": "", "multi_modal_data": {"image": payload}}, None)
        return extra["multimodal_input"].multimodal_hashes

    expected = identity([loaded])
    assert fetch.call_count == 1
    # The decoded image alone is identified by its pixels.
    assert identity([server_image]) != expected
    for payload in (path, (path,), path.read_bytes()):
        fetch.reset_mock()
        assert identity(payload) == expected
        assert fetch.call_count == (0 if isinstance(payload, bytes) else 1)
    # A relative path is a local file even when its name looks like a URL.
    monkeypatch.chdir(tmp_path)
    path.rename(f"cam:1{path.suffix}")
    assert identity(Path(f"cam:1{path.suffix}")) == expected


def test_audio_identity_uses_encoded_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import soundfile

    from tensorrt_llm.inputs import media_io

    path = tmp_path / "tone.wav"
    soundfile.write(path, np.arange(8, dtype=np.int16), 16000)
    data = path.read_bytes()
    url = "https://example.com/tone.wav"
    monkeypatch.setattr(media_io, "_safe_request_get", lambda _: SimpleNamespace(content=data))

    class Processor(_KwargsHashFakeProcessor):
        def __call__(self, inputs: dict, sampling_params: object) -> tuple[list[int], dict]:
            (audio,) = inputs["multi_modal_data"]["audio"]
            assert isinstance(audio, tuple) and audio[1] == 16000
            return [10, 101, 102, 20], {"multimodal_data": {"audio": {}}}

    process = create_input_processor_with_hash(Processor())

    def identity(item: object) -> list:
        _, extra = process({"prompt": "", "multi_modal_data": {"audio": [item]}}, None)
        return extra["multimodal_input"].multimodal_hashes

    loaded = media_io.AudioMediaIO().sourced().load_bytes(data)
    assert isinstance(loaded, AudioData)
    expected = identity(loaded)
    assert expected == identity(path) == identity(url)
    assert expected == identity("data:audio/wav;base64," + base64.b64encode(data).decode())
    # Trailing bytes do not change the decoded samples.
    assert expected != identity(data + b"extra")
    assert expected != identity((loaded.samples, loaded.sample_rate))
    assert expected != identity(AudioData(loaded.samples, loaded.sample_rate))
    assert loaded.samples.dtype == np.float32
    loaded.samples = loaded.samples.astype(np.float64)
    assert expected == identity(loaded)


def test_plain_input_processor_gets_media_unread(tmp_path):
    def plain(inputs, sampling_params):
        return [1], {"image": inputs["multi_modal_data"]["image"]}

    missing = tmp_path / "missing.png"
    process = create_input_processor_with_hash(plain)
    assert process({"prompt": "", "multi_modal_data": {"image": [missing]}}, None) == (
        [1],
        {"image": [missing]},
    )
    # An image that a loader returned with its source digest arrives plain.
    image = Image.new("RGB", (2, 2))
    loaded = {"image": [ImageData(image, "00")]}
    assert process({"prompt": "", "multi_modal_data": loaded}, None)[1]["image"][0] is image


def test_mm_item_metadata_is_materialized_when_embedding_lengths_match():
    input_processor = create_input_processor_with_hash(_ItemMetadataFakeProcessor([2]))

    _, extra = input_processor({"prompt": "unused"}, sampling_params=None)

    multimodal_data = extra["multimodal_data"]
    item_metadata = multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert item_metadata == MultimodalItemMetadata(
        item_refs=[("image", 0)],
        encoder_token_lengths=[4],
        output_embedding_lengths=[2],
    )
    assert "multimodal_embedding_lengths" not in multimodal_data
    assert "multimodal_item_refs" not in multimodal_data
    assert "multimodal_encoder_token_lengths" not in multimodal_data

    params = MultimodalParams(multimodal_data=multimodal_data)
    params.to_handle("multimodal_data")
    assert isinstance(
        params.multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY],
        MultimodalItemMetadata,
    )


def test_mm_item_metadata_rejects_mismatched_embedding_lengths():
    input_processor = create_input_processor_with_hash(_ItemMetadataFakeProcessor([1]))

    with pytest.raises(ValueError, match="do not match"):
        input_processor({"prompt": "unused"}, sampling_params=None)


def test_removed_encoder_metadata_hook_fails_before_processing() -> None:
    class OldMetadataProcessor(_ItemMetadataFakeProcessor):
        def get_mm_encoder_item_metadata(
            self, prompt_token_ids: list[int], multimodal_data: dict
        ) -> None:
            raise AssertionError("The removed hook must not be called")

    with pytest.raises(TypeError, match=r"implement get_mm_item_metadata\(\)"):
        create_input_processor_with_hash(OldMetadataProcessor([2]))


def test_mm_item_metadata_none_falls_back_to_non_item_path():
    # Generic item order does not imply that physical encoder costs or
    # item scheduling are supported.
    class NoMetadataProcessor(_ItemMetadataFakeProcessor):
        def get_mm_item_metadata(self, prompt_token_ids, multimodal_data, mm_item_order=None):
            return None

    input_processor = create_input_processor_with_hash(NoMetadataProcessor([2]))

    _, extra = input_processor({"prompt": "unused"}, sampling_params=None)

    metadata = extra["multimodal_data"][MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert metadata.item_refs == (("image", 0),)
    assert metadata.encoder_token_lengths is None
    assert metadata.output_embedding_lengths == (2,)


def test_mm_item_metadata_rejects_wrong_return_type():
    # A non-None, non-metadata return is a genuine contract violation.
    class BadMetadataProcessor(_ItemMetadataFakeProcessor):
        def get_mm_item_metadata(self, prompt_token_ids, multimodal_data, mm_item_order=None):
            return ("image", 0)

    input_processor = create_input_processor_with_hash(BadMetadataProcessor([2]))

    with pytest.raises(TypeError, match="must return a"):
        input_processor({"prompt": "unused"}, sampling_params=None)


@pytest.mark.parametrize(
    "selected, expected_refs, expected_costs, expected_lengths",
    [
        ([3, 0, 2], [("audio", 0), ("image", 0), ("image", 1)], [40, 20, 30], [4, 2, 3]),
        ([2, 0], [("image", 0), ("image", 1)], [30, 20], [3, 2]),
        ([], [], [], []),
    ],
)
def test_mm_item_metadata_selection_rebases_refs_without_mutating_source(
    selected, expected_refs, expected_costs, expected_lengths
) -> None:
    metadata = MultimodalItemMetadata(
        [("image", 1), ("video", 0), ("image", 0), ("audio", 0)],
        [20, 50, 30, 40],
        [2, 5, 3, 4],
    )

    subset = metadata.select(selected)

    assert subset == MultimodalItemMetadata(expected_refs, expected_costs, expected_lengths)
    assert metadata.item_refs == (("image", 1), ("video", 0), ("image", 0), ("audio", 0))
    assert metadata.encoder_token_lengths == (20, 50, 30, 40)
    assert metadata.output_embedding_lengths == (2, 5, 3, 4)
    assert subset is not metadata


@pytest.mark.parametrize("indices", [[3, 0, 2], [2, 0], [-1, 0], [], [1, 1]])
def test_item_metadata_selection_keeps_partitions_in_payload_order(indices) -> None:
    metadata = MultimodalItemMetadata(
        [("image", 1), ("audio", 0), ("image", 0), ("audio", 1)],
        output_embedding_lengths=[3, 1, 2, 4],
        input_partitions={
            "image": {"pixels": MultimodalItemPartition(item_lengths=(2, 3))},
            "audio": {
                "features": MultimodalItemPartition.packed([1, 4], axis=1),
                "shared": MultimodalItemPartition(item_axis=None),
            },
        },
    )
    metadata.validate()
    values = {"image": torch.arange(5), "audio": torch.arange(10).reshape(2, 5)}
    selected = metadata.select(indices)
    selected.validate()
    assert selected.encoder_token_lengths is None
    assert metadata.input_partitions["image"]["pixels"].item_lengths == (2, 3)
    assert metadata.input_partitions["audio"]["features"].item_lengths == (1, 4)
    for modality, partitions in selected.input_partitions.items():
        local_indices = [
            metadata.item_refs[i][1] for i in indices if metadata.item_refs[i][0] == modality
        ]
        name = "pixels" if modality == "image" else "features"
        source_partition = metadata.input_partitions[modality][name]
        value = source_partition.select(values[modality], local_indices)
        # A second selection uses the view's local item indices and lengths.
        first = partitions[name].select(value, [0])
        expected = source_partition.select(values[modality], local_indices[:1])
        torch.testing.assert_close(first, expected)


def test_unknown_item_costs_and_rows_remain_explicit() -> None:
    metadata = MultimodalItemMetadata([("audio", 0)])
    metadata.validate()
    params = MultimodalParams(multimodal_data={MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata})
    assert params.item_metadata is metadata
    assert params.item_metadata.encoder_token_lengths is None
    with pytest.raises(ValueError, match="requires item output embedding lengths"):
        params.get_item_layout()


@pytest.mark.parametrize("modality", MEDIA_MODALITIES)
def test_prepared_metadata_fills_unknown_model_rows(modality) -> None:
    partitions = {modality: {"features": MultimodalItemPartition()}}
    original = MultimodalItemMetadata([(modality, 0)], input_partitions=partitions)

    class Processor(_ItemMetadataFakeProcessor):
        def __call__(self, inputs, sampling_params):
            return [101, 102], {
                "multimodal_data": {
                    modality: {},
                    MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                        [(modality, 0)], output_embedding_lengths=[2]
                    ),
                }
            }

        def get_mm_item_metadata(self, prompt_token_ids, multimodal_data, mm_item_order=None):
            return original

    _, extra = create_input_processor_with_hash(Processor(None))({"prompt": "unused"}, None)
    params = MultimodalParams(multimodal_data=extra["multimodal_data"])
    assert params.get_item_layout() == (((modality, 0),), (2,))
    assert params.item_metadata.encoder_token_lengths is None
    assert params.item_metadata.input_partitions is partitions
    assert original.output_embedding_lengths is None
    assert "multimodal_embedding_lengths" not in params.multimodal_data
    assert (
        MultimodalParams(multimodal_data=params.multimodal_data).item_metadata
        is params.item_metadata
    )


@pytest.mark.parametrize("lengths", [[2, 3], [-1], ["2"]])
def test_prepared_metadata_validates_model_rows(lengths) -> None:
    class Processor(_ItemMetadataFakeProcessor):
        def get_mm_item_metadata(self, prompt_token_ids, multimodal_data, mm_item_order=None):
            return MultimodalItemMetadata([("image", 0)], output_embedding_lengths=lengths)

    with pytest.raises((TypeError, ValueError)):
        create_input_processor_with_hash(Processor([2]))({"prompt": "unused"}, None)


def test_item_metadata_roundtrips_with_shared_tensor_handles() -> None:
    import pickle

    values = torch.arange(10, dtype=torch.float32).reshape(2, 5)
    metadata = MultimodalItemMetadata(
        [("audio", 0), ("audio", 1)],
        output_embedding_lengths=[2, 3],
        input_partitions={"audio": {"features": MultimodalItemPartition(1, (2, 3))}},
    )
    params = MultimodalParams(
        multimodal_data={
            "audio": {"features": values},
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata,
        }
    )
    params.to_handle("multimodal_data")
    assert params.item_metadata is metadata
    restored = pickle.loads(pickle.dumps(params))
    restored.to_tensor("multimodal_data")
    torch.testing.assert_close(restored.multimodal_data["audio"]["features"], values)
    assert restored.item_metadata == metadata
    assert restored.encoder_state is None


@pytest.mark.parametrize("precomputed", [False, True])
def test_generic_metadata_keeps_mixed_order_without_encoder_costs(precomputed) -> None:
    class Processor(_ItemMetadataFakeProcessor):
        get_mm_item_metadata = BaseMultimodalInputProcessor.get_mm_item_metadata

        def __call__(self, inputs, sampling_params):
            refs = [(entry["modality"], entry["index"]) for entry in inputs["mm_item_order"]]
            return [101, 102], {
                "multimodal_data": {
                    "image": {},
                    "audio": {},
                    MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                        refs, output_embedding_lengths=[1, 1]
                    ),
                    **({"multimodal_embedding": torch.zeros(2, 4)} if precomputed else {}),
                }
            }

    order = [{"modality": "audio", "index": 0}, {"modality": "image", "index": 0}]
    _, extra = create_input_processor_with_hash(Processor(None))(
        {"prompt": "unused", "mm_item_order": order}, None
    )
    metadata = extra["multimodal_data"][MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert metadata.item_refs == (("audio", 0), ("image", 0))
    assert metadata.encoder_token_lengths is None
    assert metadata.output_embedding_lengths == (1, 1)


def test_processor_defers_only_text_tensors() -> None:
    from transformers import ByT5Tokenizer, LlavaNextProcessor
    from transformers.image_processing_utils import BaseImageProcessor

    from tensorrt_llm.inputs import multimodal
    from tensorrt_llm.inputs.multimodal import _call_hf_processor

    image_processor = BaseImageProcessor()
    tokenizer = ByT5Tokenizer()
    processor = LlavaNextProcessor(image_processor, tokenizer, patch_size=2)
    pixels = torch.ones(1, 1, 3, 2, 2)
    inputs = dict(text="a", images=pixels, padding=True, return_tensors="pt")
    media = {"pixel_values": pixels, "image_sizes": torch.tensor([[2, 2]])}
    with patch.object(image_processor, "preprocess", return_value=media) as image:
        expected = processor(**inputs)
        with patch.object(torch, "from_numpy", wraps=torch.from_numpy) as convert:
            result = _call_hf_processor(processor, inputs)
    assert image.call_args.kwargs["return_tensors"] == "pt"
    assert convert.call_count == len(result) - len(media)
    assert result.pixel_values is pixels
    torch.testing.assert_close(result.data, expected.data)

    inputs = dict(text=["a", "aa"], return_tensors="pt")
    with pytest.raises(ValueError) as expected:
        processor(**inputs)
    with pytest.raises(ValueError) as actual:
        _call_hf_processor(processor, inputs)
    assert str(actual.value) == str(expected.value)
    inputs["padding"] = True
    torch.testing.assert_close(_call_hf_processor(processor, inputs).data, processor(**inputs).data)

    # A new flat text option must move into text_kwargs with padding.
    options = {"truncation": True, "max_length": 1}
    with patch.object(multimodal, "_TEXT_KEYS", multimodal._TEXT_KEYS | options.keys()):
        with patch.object(torch, "from_numpy", wraps=torch.from_numpy) as convert:
            result = _call_hf_processor(processor, inputs, options)
        assert convert.call_count == len(result)
        torch.testing.assert_close(result.data, processor(**inputs, **options).data)

    inputs = dict(text="a", return_tensors="pt")
    for obj, method in ((processor, "_merge_kwargs"), (tokenizer, "_encode_plus")):
        with (
            patch.object(obj, method, wraps=getattr(obj, method)) as override,
            patch.object(torch, "from_numpy", wraps=torch.from_numpy) as convert,
        ):
            result = _call_hf_processor(processor, inputs)
        assert override.called
        convert.assert_not_called()
        torch.testing.assert_close(result.data, processor(**inputs).data)


@pytest.mark.parametrize("version", [3, 4])
def test_gemma_processor_packs_text(version: int) -> None:
    import transformers as hf
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from tensorrt_llm.inputs.multimodal import _call_hf_processor

    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"a": 0, "[PAD]": 1}, unk_token="a")),
        pad_token="[PAD]",
        extra_special_tokens={"image_token": "<image>", "boi_token": "<boi>", "eoi_token": "<eoi>"},
    )
    if version == 3:
        processor = hf.Gemma3Processor(hf.Gemma3ImageProcessor(), tokenizer)
    else:
        processor = hf.Gemma4Processor(
            hf.Gemma4AudioFeatureExtractor(),
            hf.Gemma4ImageProcessor(),
            tokenizer,
            hf.Gemma4VideoProcessor(),
        )
    inputs = dict(text="a", return_tensors="pt")
    expected = processor(**inputs)
    with patch.object(torch, "from_numpy", wraps=torch.from_numpy) as convert:
        actual = _call_hf_processor(processor, inputs)
    assert convert.call_count == len(expected)
    torch.testing.assert_close(actual.data, expected.data, check_stride=True)


def test_tokenizer_packs_single_prompt() -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import ByT5Tokenizer, PreTrainedTokenizerFast

    from tensorrt_llm.inputs.tokenization import _tokenize_ids, _tokenize_text
    from tensorrt_llm.tokenizer import TransformersTokenizer

    backend = Tokenizer(WordLevel({"a": 0, "[PAD]": 1, "b": 2, "c": 3}, unk_token="a"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", truncation_side="left"
    )
    wrapped = TransformersTokenizer(tokenizer)
    for tok, text in ((tokenizer, "a"), (wrapped, "a"), (tokenizer, ["a"]), (ByT5Tokenizer(), "a")):
        expected = tok(text, padding=True, return_tensors="pt")
        with patch.object(torch, "from_numpy", wraps=torch.from_numpy) as convert:
            result = _tokenize_text(tok, text, padding=True, return_tensors="pt")
        assert result.keys() == expected.keys()
        for key in expected:
            torch.testing.assert_close(result[key], expected[key], check_stride=True)
        assert convert.call_count == len(expected)
        assert all(isinstance(call.args[0], np.ndarray) for call in convert.call_args_list)

    for limit in (2, 1):
        before = tokenizer.backend_tokenizer.truncation
        result = _tokenize_text(
            tokenizer, "a b c", return_tensors="pt", truncation=True, max_length=limit
        )
        assert tokenizer.backend_tokenizer.truncation == before
        expected = tokenizer("a b c", return_tensors="pt", truncation=True, max_length=limit)
        torch.testing.assert_close(result.data, expected.data, check_stride=True)

    for tok in (tokenizer, wrapped):
        with patch.object(torch, "from_numpy", wraps=torch.from_numpy) as convert:
            ids = _tokenize_text(tok.encode, "a", add_special_tokens=False, return_tensors="pt")
        torch.testing.assert_close(
            ids, tok.encode("a", add_special_tokens=False, return_tensors="pt"), check_stride=True
        )
        assert convert.call_count == 1
        assert isinstance(convert.call_args.args[0], np.ndarray)

    with torch.device("meta"):
        assert _tokenize_text(wrapped, "a", return_tensors="pt").input_ids.device.type == "meta"
    with patch.object(torch, "tensor", wraps=torch.tensor) as build:
        assert _tokenize_ids(wrapped, "a", int32=True) == [0]
        build.assert_not_called()

    for text in (" ", [" "]):
        expected = tokenizer(text, return_tensors="pt")
        result = _tokenize_text(tokenizer, text, return_tensors="pt")
        assert result.input_ids.shape == (1, 0)
        for key in expected:
            torch.testing.assert_close(result[key], expected[key], check_stride=True)
    torch.testing.assert_close(
        _tokenize_text(tokenizer.encode, " ", return_tensors="pt"),
        tokenizer.encode(" ", return_tensors="pt"),
        check_stride=True,
    )


def test_tokenize_ids_preserves_only_plain_integer_lists_in_range() -> None:
    from unittest.mock import Mock, call

    from transformers import BatchEncoding

    from tensorrt_llm.inputs import tokenization

    with patch.object(tokenization, "_can_defer_tokenization", return_value=True):
        for int32, limit in ((True, 2**31), (False, 2**63)):
            for ids in ([], [-limit, 0, limit - 1]):
                tokenizer = Mock(return_value=BatchEncoding({"input_ids": ids}))
                assert tokenization._tokenize_ids(tokenizer, "a", int32=int32) is ids
                tokenizer.assert_called_once_with("a", return_tensors=None)

            for value in (-limit - 1, limit, True, 1.5, np.int64(1), None, [1]):
                encoded = BatchEncoding({"input_ids": [0, value, 2]})
                tokenizer = Mock(side_effect=[encoded, ValueError("fallback")])
                with pytest.raises(ValueError, match="fallback"):
                    tokenization._tokenize_ids(tokenizer, "a", int32=int32)
                assert tokenizer.call_args_list == [
                    call("a", return_tensors=None),
                    call("a", return_tensors="pt"),
                ]


@pytest.mark.parametrize("value", [True, 1.5])
def test_tokenize_ids_casts_mixed_lists(value: bool | float) -> None:
    from transformers import ByT5Tokenizer

    from tensorrt_llm.inputs.tokenization import _tokenize_ids

    tokenizer = ByT5Tokenizer()
    with patch.object(tokenizer, "build_inputs_with_special_tokens", return_value=[3, value, 4]):
        expected = tokenizer("abc", return_tensors="pt").input_ids[0].to(torch.int32).tolist()
        actual = _tokenize_ids(tokenizer, "abc", int32=True)
    assert actual == expected
    assert all(type(i) is int for i in actual)


def test_custom_call_keeps_tensor_options() -> None:
    from unittest.mock import Mock

    from transformers import ByT5Tokenizer, LlavaNextProcessor
    from transformers.image_processing_utils import BaseImageProcessor

    from tensorrt_llm.inputs.multimodal import _call_hf_processor
    from tensorrt_llm.inputs.tokenization import _tokenize_text

    processor = LlavaNextProcessor(BaseImageProcessor(), ByT5Tokenizer())
    inputs = dict(text=["a"], return_tensors="pt")
    for options in (
        {"text_kwargs": {"return_attention_mask": False}},
        {"audio": None, "padding": True},
    ):
        expected = processor(**inputs, **options)
        with patch.object(torch, "from_numpy", wraps=torch.from_numpy) as convert:
            actual = _call_hf_processor(processor, inputs, options)
        convert.assert_not_called()
        torch.testing.assert_close(actual.data, expected.data, check_stride=True)
    with torch.device("meta"), patch.object(torch, "from_numpy", wraps=torch.from_numpy) as convert:
        assert _call_hf_processor(processor, inputs).input_ids.device.type == "meta"
        convert.assert_not_called()

    tokenizer = Mock(tokenizer=SimpleNamespace(is_fast=True, backend_tokenizer=object()))
    assert _tokenize_text(tokenizer, "a", return_tensors="pt") is tokenizer.return_value
    tokenizer.assert_called_once_with("a", return_tensors="pt")


def test_overridden_calls_keep_tensor_options() -> None:
    from functools import wraps
    from types import MethodType

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import (
        BatchFeature,
        ByT5Tokenizer,
        LlavaNextProcessor,
        PreTrainedTokenizerFast,
    )
    from transformers.image_processing_utils import BaseImageProcessor

    from tensorrt_llm.inputs.multimodal import _call_hf_processor
    from tensorrt_llm.inputs.tokenization import _tokenize_text
    from tensorrt_llm.tokenizer.tokenizer import TransformersTokenizer

    calls = []

    class Marker:
        def __call__(self, *args: object, **kwargs: object) -> BatchFeature:
            calls.append((args, kwargs))
            ids = torch.tensor([[7, 0]]) if kwargs.get("return_tensors") == "pt" else [0]
            return BatchFeature({"input_ids": ids})

    class Fast(Marker, PreTrainedTokenizerFast):
        pass

    class Encoder(PreTrainedTokenizerFast):
        @wraps(PreTrainedTokenizerFast.encode)
        def encode(self, *args: object, **kwargs: object) -> torch.Tensor | list[int]:
            calls.append((args, kwargs))
            return torch.tensor([[7, 0]]) if kwargs.get("return_tensors") == "pt" else [0]

    class SlowEncoder(ByT5Tokenizer):
        encode = Encoder.encode

    class Slow(Marker, ByT5Tokenizer):
        pass

    class Wrapper(Marker, TransformersTokenizer):
        pass

    class Processor(Marker, LlavaNextProcessor):
        pass

    backend = Tokenizer(WordLevel({"a": 0}, unk_token="a"))
    fast = PreTrainedTokenizerFast(tokenizer_object=backend)
    encode = Encoder(tokenizer_object=backend).encode
    custom = MethodType(Marker.__call__, fast)
    for tok in (
        Fast(tokenizer_object=backend),
        Slow(),
        Wrapper(fast),
        encode,
        SlowEncoder().encode,
        custom,
    ):
        calls.clear()
        expected = tok("a", return_tensors="pt")
        result = _tokenize_text(tok, "a", return_tensors="pt")
        assert calls == [(("a",), {"return_tensors": "pt"})] * 2
        torch.testing.assert_close(result, expected)

    with patch.object(TransformersTokenizer, "__call__", Marker.__call__):
        wrapped = TransformersTokenizer(fast)
        calls.clear()
        result = _tokenize_text(wrapped, "a", return_tensors="pt")
        assert calls == [(("a",), {"return_tensors": "pt"})]
        assert result.input_ids.tolist() == [[7, 0]]

    calls.clear()
    processor = Processor(BaseImageProcessor(), ByT5Tokenizer())
    inputs = dict(text="a", return_tensors="pt")
    expected = processor(**inputs)
    result = _call_hf_processor(processor, inputs)
    assert calls == [((), inputs)] * 2
    torch.testing.assert_close(result.data, expected.data)

    for tok, method in ((fast, "_encode_plus"), (ByT5Tokenizer(), "prepare_for_model")):
        with patch.object(tok, method, wraps=getattr(tok, method)) as override:
            expected = tok("a", return_tensors="pt")
            result = _tokenize_text(tok, "a", return_tensors="pt")
        assert [call.kwargs["return_tensors"] for call in override.call_args_list] == ["pt", "pt"]
        torch.testing.assert_close(result.data, expected.data)


def test_prompt_ids_pack_only_int64_lists() -> None:
    ids = [-(2**63), 2**33, 2**63 - 1]
    with patch.object(torch, "as_tensor", wraps=torch.as_tensor) as convert:
        packed = _as_cpu_tensor(ids)
    assert isinstance(convert.call_args.args[0], np.ndarray)
    torch.testing.assert_close(packed, torch.tensor(ids), check_stride=True)
    ids[0] = 0
    assert packed[0] == -(2**63)

    for values in ([], [[]], [True], [1, 2.5], [np.int32(5)], [[1], [2]]):
        torch.testing.assert_close(_as_cpu_tensor(values), torch.as_tensor(values))
    for invalid in ([[1, 2], [3]], [1, 2**63]):
        with pytest.raises((ValueError, RuntimeError, OverflowError)) as expected:
            torch.as_tensor(invalid)
        with pytest.raises(type(expected.value)) as actual:
            _as_cpu_tensor(invalid)
        assert str(actual.value) == str(expected.value)

    tensor = torch.arange(6, dtype=torch.int32)[::2]
    assert _as_cpu_tensor(tensor) is tensor
    with torch.device("meta"), pytest.raises(ValueError, match="got meta"):
        _as_cpu_tensor([1])


def test_maybe_compute_mm_embed_cumsum_populates_py_multimodal_data():
    """Producer writes a flat int64 cumsum tensor at py_multimodal_data[multimodal_embed_mask_cumsum]."""

    class FakeProcessor:
        def get_vocab_size(self):
            return 1000

        def get_mm_token_ids(self):
            return None

        def get_mm_special_token_ids(self):
            return torch.tensor([2000])

    # [text, img, img, special, img, img, img, text]
    prompt_token_ids = [10, 1001, 1002, 2000, 1003, 1004, 1005, 20]
    extra = {"multimodal_data": {}}
    maybe_compute_mm_embed_cumsum(prompt_token_ids, extra, FakeProcessor())

    cumsum = extra["multimodal_data"]["multimodal_embed_mask_cumsum"]
    torch.testing.assert_close(
        cumsum,
        torch.tensor([0, 1, 2, 2, 3, 4, 5, 5], dtype=torch.int64),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("cached_cumsum", [None, torch.tensor([0, 1], dtype=torch.int64)])
def test_existing_mm_cumsum_preserves_storage_and_backfills_block_alignment(
    cached_cumsum: torch.Tensor | None,
) -> None:
    processor = SimpleNamespace(mm_bidirectional_blocks=True)
    data = {"multimodal_embed_mask_cumsum": cached_cumsum}

    maybe_compute_mm_embed_cumsum([10, 101], {"multimodal_data": data}, processor)

    assert data["multimodal_embed_mask_cumsum"] is cached_cumsum
    assert data["mm_bidirectional_blocks"] is True


def test_tokenized_multimodal_builds_metadata_from_final_embedding_slots():
    """Final expanded prompt layout wins over dummy-placeholder metadata."""

    class FakeProcessor(_KwargsHashFakeProcessor):
        def get_text_with_mm_placeholders(self, mm_counts):
            assert mm_counts == {"image": 1}
            return "<image>"

        def __call__(self, inputs, sampling_params):
            # The processor expands the original token IDs before the wrapper derives item lengths.
            assert inputs["prompt_token_ids"] == [10, 98, 20]
            expanded_ids, _ = self.expand_prompt_token_ids_for_mm(inputs["prompt_token_ids"], [4])
            return expanded_ids, {
                "multimodal_data": {
                    MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                        [("image", 0)], output_embedding_lengths=None
                    ),
                }
            }

        def expand_prompt_token_ids_for_mm(self, prompt_token_ids, num_mm_tokens, **kwargs):
            assert prompt_token_ids == [10, 98, 20]
            assert num_mm_tokens == [4]
            return [10, 101, 102, 200, 103, 20], None

        def get_vocab_size(self):
            return 100

        def get_mm_token_ids(self):
            return None

        def get_mm_special_token_ids(self):
            return torch.tensor([200])

    input_processor = create_input_processor_with_hash(FakeProcessor())

    prompt_token_ids, extra = input_processor(
        {
            "prompt_token_ids": [10, 98, 20],
            "multi_modal_data": {"image": [torch.tensor([1])]},
        },
        sampling_params=None,
    )

    assert prompt_token_ids == [10, 101, 102, 200, 103, 20]
    assert extra["multimodal_data"][
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY
    ].output_embedding_lengths == (3,)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("modality", "caller", "decoded", "kinds"),
    [
        ("image", torch.zeros(3, 4, 8), Image.new("RGB", (8, 4)), "float tensor and PIL image"),
        (
            "video",
            VideoData([torch.zeros(3, 4, 8)], {}),
            VideoData(np.zeros((1, 4, 8, 3), dtype=np.uint8), {}),
            "float tensor and uint8 array",
        ),
        (
            "image",
            np.zeros((4, 8, 3), dtype=np.float32),
            torch.zeros((3, 4, 8), dtype=torch.uint8),
            "float array and uint8 tensor",
        ),
    ],
)
def test_reject_mixed_media_representations(modality, caller, decoded, kinds, reverse) -> None:
    wrapped = create_input_processor_with_hash(_KwargsHashFakeProcessor())
    items = [decoded, caller] if reverse else [caller, decoded]

    with pytest.raises(
        ValueError,
        match=f"{modality} inputs in one request must use one representation; got {kinds}",
    ):
        wrapped({"prompt": "two items", "multi_modal_data": {modality: items}}, None)


def test_hashing_probe_latches_off_only_when_the_basic_path_alone_succeeds() -> None:
    class Processor(_KwargsHashFakeProcessor):
        multimodal_hashing_supported = None
        reject = True
        concurrent_probe = False
        media_tokens = True
        hash_error = False

        def __call__(self, inputs: dict, sampling_params: object) -> tuple[list[int], dict]:
            if self.reject:
                raise ValueError("prompt too long")
            if self.concurrent_probe:
                # A concurrent first-time probe succeeds while this fallback runs.
                self.multimodal_hashing_supported = True
            ids = [10, 101, 102, 20] if self.media_tokens else [10, 20]
            return ids, {"multimodal_data": {"image": {}}}

        def get_mm_item_hash_inputs(self, *args) -> list[dict]:
            if self.hash_error:
                raise ValueError("geometry unavailable")
            return super().get_mm_item_hash_inputs(*args)

    processor = Processor()
    wrapped = create_input_processor_with_hash(processor)
    inputs = {"prompt": "unused", "multi_modal_data": {"image": [np.array([1], dtype=np.uint8)]}}
    # A request both paths reject says nothing about hashing support.
    with pytest.raises(ValueError, match="prompt too long"):
        wrapped(inputs, None)
    assert processor.multimodal_hashing_supported is None
    processor.reject = False
    # Items missing from the prompt are rejected and keep the latch, before and
    # after a successful probe.
    for latch in (None, True):
        # The span check comes first, so a hashing error cannot change the latch.
        processor.media_tokens, processor.hash_error = False, True
        with pytest.raises(
            ValueError, match=r"Processor cannot place the media items \[\('image', 0\)\]"
        ):
            wrapped(inputs, None)
        assert processor.multimodal_hashing_supported is latch
        processor.media_tokens, processor.hash_error = True, False
        _, extra = wrapped(inputs, None)
        assert processor.multimodal_hashing_supported is True
        assert extra["multimodal_input"].multimodal_hashes
    # An empty payload of another modality does not turn item identity off.
    media = {**inputs["multi_modal_data"], "image_embeds": []}
    _, extra = wrapped({**inputs, "multi_modal_data": media}, None)
    assert extra["multimodal_input"].multimodal_hashes
    # A hashing error rejects the request after a successful probe and turns
    # hashing off when the probe itself fails.
    processor.hash_error = True
    with pytest.raises(ValueError, match="geometry unavailable"):
        wrapped(inputs, None)
    processor.multimodal_hashing_supported = None
    _, extra = wrapped(inputs, None)
    assert "multimodal_input" not in extra
    assert processor.multimodal_hashing_supported is False
    # A concurrent probe's success stands.
    processor.multimodal_hashing_supported = None
    processor.concurrent_probe = True
    wrapped(inputs, None)
    assert processor.multimodal_hashing_supported is True
    # Mixed media without an item order cannot be placed either.
    processor.hash_error = processor.concurrent_probe = False
    video = VideoData(frames=[np.full((2, 2, 3), 2, dtype=np.uint8)], metadata={})
    mixed = {
        "prompt": "unused",
        "multi_modal_data": {**inputs["multi_modal_data"], "video": [video]},
    }
    with pytest.raises(ValueError, match="cannot place the media items"):
        wrapped(mixed, None)


@pytest.mark.parametrize("extra", [{}, {"multimodal_data": {}}])
def test_media_the_processor_does_not_use_is_rejected(extra: dict) -> None:
    class Processor(_KwargsHashFakeProcessor):
        def __call__(self, inputs: dict, sampling_params: object) -> tuple[list[int], dict]:
            # The prompt keeps two placeholders of the media left out.
            return [10, 101, 20, 102], copy.deepcopy(extra)

    wrapped = create_input_processor_with_hash(Processor())
    video = VideoData(frames=[np.full((2, 2, 3), 2, dtype=np.uint8)], metadata={})
    with pytest.raises(ValueError, match=r"Processor did not use the \['video'\] input"):
        wrapped({"prompt": "unused", "multi_modal_data": {"video": [video]}}, None)
    ids, _ = wrapped({"prompt": "unused", "multi_modal_data": {"video": []}}, None)
    assert ids == [10, 101, 20, 102]


def test_mixed_hashing_uses_processor_metadata_without_frontend_order(mocker) -> None:
    from tensorrt_llm.inputs import registry

    classify_tokens = mocker.spy(registry, "_compute_mm_masks")

    class Processor(_KwargsHashFakeProcessor):
        def __call__(self, inputs: dict, sampling_params: object) -> tuple[list[int], dict]:
            return [10, 101, 102, 20, 101, 102, 30], {"multimodal_data": {"image": {}, "video": {}}}

        def get_mm_item_metadata(
            self,
            prompt_token_ids: list[int],
            multimodal_data: dict,
            mm_item_order: list[dict[str, object]] | None = None,
        ) -> MultimodalItemMetadata:
            return MultimodalItemMetadata([("video", 0), ("image", 0)], [16, 8], [2, 2])

    processor = Processor()
    wrapped = create_input_processor_with_hash(processor)
    inputs = {
        "prompt": "unused",
        "multi_modal_data": {
            "image": [Image.new("RGB", (2, 2))],
            "video": [VideoData(frames=[np.full((2, 2, 3), 2, dtype=np.uint8)], metadata={})],
        },
    }

    _, extra = wrapped(inputs, None)
    assert classify_tokens.call_count == 1
    mm_input = extra["multimodal_input"]
    assert mm_input.multimodal_positions == [1, 4]
    metadata = extra["multimodal_data"][MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert metadata.item_refs == (("video", 0), ("image", 0))
    assert metadata.encoder_token_lengths == (16, 8)
    assert metadata.output_embedding_lengths == (2, 2)


def test_media_scales_are_checked_per_modality_with_reuse_disabled(mocker, tmp_path) -> None:
    from tensorrt_llm.inputs import registry
    from tensorrt_llm.llmapi.llm import BaseLLM
    from tensorrt_llm.sampling_params import SamplingParams

    llm = mocker.Mock(spec=BaseLLM)
    llm.args = SimpleNamespace(
        disable_mm_encoder=False, kv_cache_config=SimpleNamespace(enable_block_reuse=False)
    )
    llm.input_processor = _KwargsHashFakeProcessor()
    llm._copy_prompt_inputs.side_effect = BaseLLM._copy_prompt_inputs
    llm._is_encoder_decoder_model.return_value = False
    image = torch.zeros(3, 4, 8)
    frame = Image.new("RGB", (8, 4))
    media = {"image": [image], "video": [VideoData([frame], {})]}
    order = [{"modality": modality, "index": 0} for modality in media]
    inputs = {"prompt": "", "multi_modal_data": media, "mm_item_order": order}
    ids, _, _, _ = BaseLLM._preprocess(llm, inputs, SamplingParams())
    assert ids == [10, 101, 102, 20]

    # A PNG path is checked as the PIL image it decodes to.
    path = tmp_path / "frame.png"
    frame.save(path)
    media["image"] = [image, path]
    with pytest.raises(ValueError, match="image inputs in one request must use one"):
        BaseLLM._preprocess(llm, inputs, SamplingParams())

    # An encoded clip is checked as the frames it decodes to.
    mocker.patch.object(registry.VideoMediaIO, "load_bytes", return_value=VideoData([frame], {}))
    media["image"] = [image]
    media["video"] = [VideoData([image], {}), b"clip"]
    order.append({"modality": "video", "index": 1})
    with pytest.raises(ValueError, match="video inputs in one request must use one"):
        BaseLLM._preprocess(llm, inputs, SamplingParams())


@pytest.mark.parametrize("hashing_enabled", [False, True])
@pytest.mark.parametrize("hook_returns_metadata", [False, True])
def test_mm_item_metadata_rejects_conflicting_prompt_order(
    hashing_enabled: bool, hook_returns_metadata: bool
) -> None:
    class Processor(_KwargsHashFakeProcessor):
        multimodal_hashing_supported = hashing_enabled

        def __call__(self, inputs: dict, sampling_params: object) -> tuple[list[int], dict]:
            return [10, 101, 102, 20, 101, 102, 30], {
                "multimodal_data": {
                    "image": {},
                    "video": {},
                    MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                        [("video", 0), ("image", 0)], output_embedding_lengths=[2, 2]
                    ),
                }
            }

        def get_mm_item_metadata(
            self, prompt_token_ids: list[int], multimodal_data: dict, mm_item_order=None
        ) -> MultimodalItemMetadata | None:
            if hook_returns_metadata:
                return MultimodalItemMetadata([("video", 0), ("image", 0)], [4, 4], [2, 2])
            return None

    processor = Processor()
    inputs = {
        "prompt": "unused",
        "multi_modal_data": {
            "image": [np.array([1], dtype=np.uint8)],
            "video": [VideoData(frames=[np.full((2, 2, 3), 2, dtype=np.uint8)], metadata={})],
        },
        "mm_item_order": [{"modality": "image", "index": 0}, {"modality": "video", "index": 0}],
    }

    wrapped = create_input_processor_with_hash(processor)
    with pytest.raises(ValueError, match="item references do not match the prompt item order"):
        wrapped(inputs, None)
    inputs["mm_item_order"].reverse()
    _, extra = wrapped(inputs, None)
    metadata = extra["multimodal_data"][MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert metadata.item_refs == (("video", 0), ("image", 0))
    assert metadata.output_embedding_lengths == (2, 2)
    assert processor.multimodal_hashing_supported is hashing_enabled


@pytest.mark.parametrize(
    "order", [[{"modality": "image", "index": 3}], [{"modality": "video", "index": 0}]]
)
def test_item_order_is_checked_before_the_processor_reads_it(order: list[dict]) -> None:
    class Processor(_KwargsHashFakeProcessor):
        def __call__(self, inputs: dict, sampling_params: object) -> tuple[list[int], dict]:
            # Index the items by the caller's order, as Nemotron-H does.
            lengths = {"image": [2]}
            assert [lengths[entry["modality"]][entry["index"]] for entry in inputs["mm_item_order"]]
            return [10, 101, 102, 20], {"multimodal_data": {"image": {}}}

    inputs = {
        "prompt": "unused",
        "multi_modal_data": {"image": [Image.new("RGB", (2, 2))]},
        "mm_item_order": order,
    }
    with pytest.raises(ValueError, match="item references do not match the provided media"):
        create_input_processor_with_hash(Processor())(inputs, None)


def _process_mm_contract(
    modalities: list[str],
    token_ids: list[int],
    explicit_ids: list[int] | None,
    special_ids: list[int] | None,
    *,
    hashing_enabled: bool = True,
    use_uuids: bool = False,
    frontend_order: bool = True,
) -> tuple[list[int], dict]:
    item_refs = [(modality, 0) for modality in modalities]
    num_items = len(item_refs)

    class Processor(_KwargsHashFakeProcessor):
        multimodal_hashing_supported = hashing_enabled
        mm_bidirectional_blocks = True

        def __call__(self, inputs: dict, sampling_params: object) -> tuple[list[int], dict]:
            return list(token_ids), {
                "multimodal_data": {
                    **{modality: {} for modality in modalities},
                    MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                        item_refs, output_embedding_lengths=[2] * num_items
                    ),
                }
            }

        def get_mm_token_ids(self) -> torch.Tensor | None:
            return torch.tensor(explicit_ids) if explicit_ids is not None else None

        def get_mm_special_token_ids(self) -> torch.Tensor | None:
            return torch.tensor(special_ids) if special_ids is not None else None

        def get_mm_item_metadata(
            self, prompt_token_ids: list[int], multimodal_data: dict, mm_item_order=None
        ) -> MultimodalItemMetadata:
            return MultimodalItemMetadata(item_refs, [4] * num_items, [2] * num_items)

    media = {
        "image": [np.array([1], dtype=np.uint8)],
        "video": [VideoData(frames=[np.full((2, 2, 3), 2, dtype=np.uint8)], metadata={})],
        "audio": [AudioData(samples=np.array([0.25, -0.5], dtype=np.float32), sample_rate=16000)],
    }
    inputs = {
        "prompt": "unused",
        "multi_modal_data": {key: value for key, value in media.items() if key in modalities},
        "mm_item_order": [
            {"modality": modality, "index": 0, "placeholder": f"<{modality}>"}
            for modality in modalities
        ],
    }
    if not frontend_order:
        inputs.pop("mm_item_order")
    if use_uuids:
        inputs["multi_modal_uuids"] = {modality: [f"{modality}-id"] for modality in modalities}

    return create_input_processor_with_hash(Processor())(inputs, None)


@pytest.mark.parametrize("hashing_enabled", [False, True], ids=["fallback", "hashing"])
@pytest.mark.parametrize(
    "modalities,token_ids,explicit_ids,special_ids,expected_cumsum,expected_runs",
    [
        (["image"], [10, 101, 102, 20], None, None, [0, 1, 2, 2], ([0, 1], [1], [2])),
        (["image"], [10, 101, 102, 20], [101, 102], None, [0, 1, 2, 2], ([0, 1], [1], [2])),
        (
            ["image"],
            [10, 101, 200, 102, 20],
            [101, 102],
            [200],
            [0, 1, 1, 2, 2],
            ([0, 1], [1], [3]),
        ),
        (["video"], [10, 101, 20, 102, 30], None, None, [0, 1, 1, 2, 2], ([0, 2], [1, 3], [1, 1])),
        (["audio"], [10, 101, 102, 20], [101, 102], None, [0, 1, 2, 2], ([0, 1], [1], [2])),
        (
            ["video", "image", "audio"],
            [10, 101, 102, 20, 101, 102, 30, 101, 102, 40],
            [101, 102],
            None,
            [0, 1, 2, 2, 3, 4, 4, 5, 6, 6],
            ([0, 1, 2, 3], [1, 4, 7], [2, 2, 2]),
        ),
    ],
    ids=[
        "out-of-vocab-image",
        "explicit-image-tokens",
        "image-framing-token",
        "video-interleaved-text",
        "audio",
        "mixed-prompt-order",
    ],
)
def test_multimodal_input_contract_snapshot(
    modalities: list[str],
    token_ids: list[int],
    explicit_ids: list[int] | None,
    special_ids: list[int] | None,
    expected_cumsum: list[int],
    expected_runs: tuple[list[int], list[int], list[int]],
    hashing_enabled: bool,
) -> None:
    """Pin framework metadata independently of model-specific media encoding."""
    actual_token_ids, extra = _process_mm_contract(
        modalities, token_ids, explicit_ids, special_ids, hashing_enabled=hashing_enabled
    )
    item_refs = [(modality, 0) for modality in modalities]
    num_items = len(item_refs)

    assert actual_token_ids == token_ids
    data = extra["multimodal_data"]
    cumsum = data["multimodal_embed_mask_cumsum"]
    assert cumsum.dtype == torch.int64
    assert cumsum.device.type == "cpu"
    assert cumsum.tolist() == expected_cumsum
    assert data["mm_bidirectional_blocks"] is True
    assert "multimodal_embedding_lengths" not in data
    assert data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] == MultimodalItemMetadata(
        item_refs, [4] * num_items, [2] * num_items
    )
    if not hashing_enabled:
        assert "multimodal_input" not in extra
        return

    mm_input = extra["multimodal_input"]
    assert mm_input.multimodal_uuids is None
    assert mm_input.multimodal_positions == [1 + 3 * index for index in range(num_items)]
    assert mm_input.multimodal_lengths == [2 + len(special_ids or [])] * num_items
    assert (
        mm_input.multimodal_item_run_cu_offsets,
        mm_input.multimodal_run_positions,
        mm_input.multimodal_run_lengths,
    ) == expected_runs
    if special_ids:
        assert data["special_token_offsets"] == [1]


@pytest.mark.parametrize("use_uuids", [False, True], ids=["content", "uuid"])
@pytest.mark.parametrize("frontend_order", [False, True], ids=["record-order", "frontend-order"])
def test_hashes_and_uuids_follow_common_item_refs(use_uuids: bool, frontend_order: bool) -> None:
    modalities = ["video", "image", "audio"]
    _, extra = _process_mm_contract(
        modalities,
        [10, 101, 102, 20, 101, 102, 30, 101, 102, 40],
        [101, 102],
        None,
        use_uuids=use_uuids,
        frontend_order=frontend_order,
    )
    mm_input = extra["multimodal_input"]
    # Each item keeps the digest it gets alone, in prompt order.
    alone = {
        modality: _process_mm_contract(
            [modality], [10, 101, 102, 20], [101, 102], None, use_uuids=use_uuids
        )[1]["multimodal_input"].multimodal_hashes[0]
        for modality in modalities
    }
    assert len({tuple(digest) for digest in alone.values()}) == len(modalities)
    assert mm_input.multimodal_hashes == [alone[modality] for modality in modalities]
    assert mm_input.multimodal_uuids == (
        [f"{modality}-id" for modality in modalities] if use_uuids else None
    )
    assert mm_input.multimodal_positions == [1, 4, 7]
    assert extra["multimodal_data"][MULTIMODAL_ENCODER_ITEM_METADATA_KEY].item_refs == tuple(
        (modality, 0) for modality in modalities
    )


def test_ignored_video_metadata_keeps_hashing_enabled() -> None:
    processor = _KwargsHashFakeProcessor()
    process = create_input_processor_with_hash(processor)
    inputs = {
        "prompt": "unused",
        "multi_modal_data": {"video": [VideoData(np.zeros((2, 4, 4, 3), np.uint8), {})]},
    }

    def key(options: dict) -> list[list[int]]:
        _, extra = process({**inputs, "mm_processor_kwargs": options}, None)
        return extra["multimodal_input"].multimodal_hashes

    for record in ({"fps": object()}, []):
        options = {"video_metadata": record}
        assert key(options) != key(options)
    assert processor.multimodal_hashing_supported is True
    assert key({}) == key({})


def test_video_option_spellings_share_one_item_hash() -> None:
    process = create_input_processor_with_hash(_KwargsHashFakeProcessor())

    def keys(options: dict) -> list[list[int]]:
        video = VideoData(np.zeros((2, 4, 4, 3), np.uint8), {})
        inputs = {"prompt": "", "multi_modal_data": {"video": [video]}}
        _, extra = process({**inputs, "mm_processor_kwargs": options}, None)
        return extra["multimodal_input"].multimodal_hashes

    assert keys({"num_frames": 4}) == keys({"videos_kwargs": {"num_frames": 4}})
    assert keys({"do_sample_frames": None}) == keys({"videos_kwargs": {"do_sample_frames": False}})
    # Null or empty options leave the item hash as it is without options.
    assert keys({"videos_kwargs": None}) == keys({"video_metadata": None}) == keys({})
    assert keys({"num_frames": 4}) != keys({})
    # With a videos_kwargs mapping, HF does not apply the direct options to videos.
    resize = {"do_resize": False}
    assert keys({**resize, "fps": 2}) != keys({**resize, "videos_kwargs": {"fps": 2}})
    assert keys(resize) != keys({**resize, "videos_kwargs": {}})
    # A processor outside the video contract still reads an fps too large for a float.
    assert keys({"fps": 10**400})[0] != keys({})[0]


def test_processor_settings_scope_item_identity(monkeypatch, tmp_path):
    from tensorrt_llm.inputs import media_io

    class Processor(_KwargsHashFakeProcessor):
        grid = (1, 32, 64)
        steps = []

        def get_mm_item_hash_inputs(self, *args):
            self.steps.append("identify")
            return super().get_mm_item_hash_inputs(*args)

        def __call__(self, inputs, sampling_params):
            self.steps.append("process")
            ids, extra = super().__call__(inputs, sampling_params)
            ((modality, items),) = inputs["multi_modal_data"].items()
            count = len(items)
            extra["multimodal_data"][modality] = {f"{modality}_grid_thw": [self.grid] * count}
            extra["multimodal_data"][MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = MultimodalItemMetadata(
                [(modality, i) for i in range(count)], output_embedding_lengths=[2] * count
            )
            return ids * count, extra

    processor = Processor()
    process = create_input_processor_with_hash(processor)
    request = {
        "prompt": "unused",
        "multi_modal_data": {"image": [torch.tensor([1])]},
    }

    def identity(settings):
        _, extra = process({**request, "mm_processor_kwargs": settings}, None)
        return extra["multimodal_input"].multimodal_hashes

    # Settings without a canonical encoding get a random scope and share no entries.
    nested = []
    for _ in range(sys.getrecursionlimit()):
        nested = [nested]
    for custom in ({"custom": object()}, {"custom": 10**700}, {"custom": nested}):
        assert identity(custom) != identity(custom)
    assert identity({"a": torch.tensor([1]), "b": [2, 3]}) == identity(
        {"b": [2, 3], "a": torch.tensor([1])}
    )
    assert identity({"do_normalize": True}) != identity({"do_normalize": False})
    settings = identity({"images_kwargs": {"device": torch.device("cpu"), "dtype": torch.bfloat16}})
    assert settings == identity({"images_kwargs": {"device": "cpu", "dtype": "torch.bfloat16"}})
    assert settings != identity({"images_kwargs": {"device": "cpu", "dtype": torch.float32}})
    first = identity({})
    # The identity holds request inputs only: it is computed before the
    # processor runs, and the processed output cannot change it.
    assert processor.steps[-2:] == ["identify", "process"]
    processor.grid = (1, 64, 32)
    assert identity({}) == first
    request["multi_modal_data"]["image"][0] = request["multi_modal_data"]["image"][0].numpy()
    assert identity({}) != first
    image = torch.tensor([0.25])
    request["multi_modal_data"]["image"] = [image, image]
    homogeneous = identity({})
    request["multi_modal_data"]["image"][1] = torch.tensor([0.75])
    changed_sibling = identity({})
    assert changed_sibling[0] == homogeneous[0]
    assert changed_sibling[1] != homogeneous[1]
    # A setting the processor resolves for one item changes only that item's key.
    with monkeypatch.context() as patch:
        patch.setattr(processor, "get_mm_item_hash_inputs", lambda *_: [{}, {"scale": 2}])
        resolved = identity({})
        patch.setattr(processor, "get_mm_item_hash_inputs", lambda *_: [{}, {}])
        assert identity({})[0] == resolved[0]
        assert identity({})[1] != resolved[1]
        # A value without a canonical encoding keeps its item out of shared entries.
        patch.setattr(processor, "get_mm_item_hash_inputs", lambda *_: [{}, {"scale": Decimal(2)}])
        unshared = identity({})
        assert unshared[0] == resolved[0] and unshared[1] != identity({})[1]
    # A file is identified by its bytes, as a video is. A decoded copy of it is
    # identified by its pixels.
    jpeg = tmp_path / "image.jpg"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(jpeg)
    request["multi_modal_data"]["image"] = [jpeg]
    from_file = identity({})
    request["multi_modal_data"]["image"] = [jpeg.read_bytes()]
    assert identity({}) == from_file
    with Image.open(jpeg) as opened:
        request["multi_modal_data"]["image"] = [opened.convert("RGB")]
    assert identity({}) != from_file

    # A channel-ambiguous clip can inherit its layout from the first clip.
    clips = {
        name: VideoData(np.zeros((2, height, width, 3), dtype=np.uint8), {})
        for name, height, width in ((b"target", 3, 3), (b"peer", 64, 64), (b"wide", 40, 48))
    }

    def decode_video(source, *args, raw_bytes_hash, **kwargs):
        clips[source].raw_bytes_hash = raw_bytes_hash
        return clips[source]

    monkeypatch.setattr(media_io, "_select_cv2_stream_buffered_backend", lambda: 1)
    monkeypatch.setattr(media_io, "_load_video_by_cv2", decode_video)
    path = tmp_path / "clip"
    path.write_bytes(b"target")
    request["multi_modal_data"] = {"video": [path]}
    raw_key = identity({})
    request["multi_modal_data"] = {"video": [media_io.VideoMediaIO().load_file(str(path))]}
    assert identity({}) == raw_key
    clips[b"target"].metadata["frames_indices"] = [0, 1]
    request["multi_modal_data"] = {"video": [path]}
    assert identity({}) != raw_key
    for target, *peers in (clips.values(), clips.keys()):
        request["multi_modal_data"] = {"video": [target]}
        solo = identity({})[0]
        paired = []
        for peer in peers:
            request["multi_modal_data"]["video"] = [peer, target]
            paired.append(identity({})[1])
        assert paired[0] == paired[1] != solo
    # A processor can turn CHW tensor frames into HWC before the channel axis is
    # inferred, so a frame 3 pixels high is ambiguous there too.
    low, tall = (VideoData([torch.zeros(3, h, 8, dtype=torch.uint8)] * 2, {}) for h in (3, 64))
    request["multi_modal_data"] = {"video": [low]}
    solo = identity({})[0]
    request["multi_modal_data"] = {"video": [tall, low]}
    assert identity({})[1] != solo

    request["multi_modal_data"] = {"video": [b"target"]}
    request["multi_modal_uuids"] = {"video": ["clip"]}
    first = identity({})
    # A UUID is hashed with the encoded clip: equal frames from other bytes differ.
    target = clips[b"target"]
    clips[b"copy"] = VideoData(target.frames.copy(), dict(target.metadata))
    request["multi_modal_data"] = {"video": [b"copy"]}
    assert identity({}) != first
    request["multi_modal_data"] = {"video": [b"target"]}
    request["multi_modal_uuids"] = {"video": ["other"]}
    assert identity({}) != first
    request["multi_modal_uuids"] = {"video": ["clip"]}
    assert identity({}) == first
    target.metadata["frames_indices"] = [2, 3]
    assert identity({}) != first


def test_clip_decoded_by_the_processor_is_keyed_by_its_source_bytes() -> None:
    clip = VideoData(np.zeros((2, 4, 4, 3), dtype=np.uint8), {"frames_indices": [0, 1]})

    class Processor(_KwargsHashFakeProcessor):
        # Decodes encoded clips with its own sampling, as Kimi K2.5 does.
        def decode_videos(self, inputs):
            if inputs["multi_modal_data"]["video"] == [b"encoded"]:
                inputs = {**inputs, "multi_modal_data": {"video": [clip]}}
            return inputs

    process = create_input_processor_with_hash(Processor())

    def identity(video):
        _, extra = process({"prompt": "unused", "multi_modal_data": {"video": [video]}}, None)
        return extra["multimodal_input"].multimodal_hashes

    # The key reads the source digest and the metadata, not every frame.
    loaded = VideoData(clip.frames, clip.metadata, raw_bytes_hash=blake3(b"encoded").hexdigest())
    assert identity(b"encoded") == identity(loaded) != identity(clip)
    assert clip.raw_bytes_hash is None


def test_clip_decoded_by_the_processor_has_no_encoded_size_limit(tmp_path, monkeypatch) -> None:
    clip = VideoData(np.zeros((2, 4, 4, 3), dtype=np.uint8), {"frames_indices": [0, 1]})
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"encoded")
    monkeypatch.setattr("tensorrt_llm.inputs.media_io._MAX_RESPONSE_BYTES", 4)

    class Processor(_KwargsHashFakeProcessor):
        def decode_videos(self, inputs):
            videos = inputs["multi_modal_data"]["video"]
            if videos[0] is clip:
                return inputs
            self.sources = list(videos)
            return {**inputs, "multi_modal_data": {"video": [clip]}}

    def opened(*args, **kwargs):
        raise AssertionError("File was read into memory")

    def process(decodes_video_bytes, source=path, hashing=None):
        processor = Processor()
        processor.decodes_video_bytes = decodes_video_bytes
        processor.multimodal_hashing_supported = hashing
        request = {"prompt": "unused", "multi_modal_data": {"video": [source]}}
        with monkeypatch.context() as context:
            context.setattr(Path, "open", opened)
            if hashing is False:
                context.setattr(os, "open", opened)
            extra = create_input_processor_with_hash(processor)(request, None)[1]
        identity = extra.get("multimodal_input")
        return processor.sources, identity and identity.multimodal_hashes

    def assert_not_opened(decodes_video_bytes):
        with pytest.raises(ValueError, match="maximum allowed size"):
            process(decodes_video_bytes)

    # The standard decoder would reject this file, so it is not opened.
    assert_not_opened(False)
    # A processor with its own decoder gets the path of a local file, which is
    # hashed without loading it, and has the key of the same clip as bytes.
    sources, digests = process(True)
    assert sources == [os.path.realpath(path)] and len(digests) == 1
    assert process(True, b"encoded") == ([b"encoded"], digests)
    assert process(True, path.as_uri()) == (sources, digests)
    # With item hashing off for the processor the file is not opened at all.
    assert process(True, hashing=False) == (sources, None)

    # The state is read once: a concurrent first request that turns hashing on
    # after the file was left unhashed does not fail this one.
    class Racing(Processor):
        decodes_video_bytes = True
        multimodal_hashing_supported = property(lambda self: self.states.pop(0))

    racing = Racing(states=[False, True])
    request = {"prompt": "unused", "multi_modal_data": {"video": [path]}}
    assert "multimodal_input" not in create_input_processor_with_hash(racing)(request, None)[1]
    # Kimi K2.5 decodes clips itself. Kimi K3 derives from it but takes images only.
    from tensorrt_llm._torch.models.modeling_kimi_k3_vl import KimiK3InputProcessor
    from tensorrt_llm._torch.models.modeling_kimi_k25 import KimiK25InputProcessor

    assert KimiK25InputProcessor.decodes_video_bytes is True
    assert_not_opened(KimiK3InputProcessor.decodes_video_bytes)


@pytest.mark.parametrize("case", ["fifo", "changed", "undecoded"])
def test_local_clip_of_a_decoding_processor_is_rejected(case, tmp_path) -> None:
    clip = VideoData(np.zeros((2, 4, 4, 3), dtype=np.uint8), {"frames_indices": [0, 1]})
    path = tmp_path / "clip.mp4"
    if case == "fifo":
        os.mkfifo(path)
    else:
        path.write_bytes(b"encoded")

    class Processor(_KwargsHashFakeProcessor):
        decodes_video_bytes = True

        def decode_videos(self, inputs):
            if case == "changed":
                path.write_bytes(b"another clip")
            if case != "undecoded":
                inputs = {**inputs, "multi_modal_data": {"video": [clip]}}
            return inputs

    request = {"prompt": "unused", "multi_modal_data": {"video": [path]}}
    message = "not a regular file" if case == "fifo" else "changed during the request or was not"
    with pytest.raises(ValueError, match=message):
        create_input_processor_with_hash(Processor())(request, None)


def test_processor_fingerprint_keeps_its_checkpoint_snapshot(tmp_path, monkeypatch):
    def processor(path=tmp_path, **settings):
        result = _KwargsHashFakeProcessor(_model_path=path, **settings)
        return create_input_processor_with_hash(result)

    def image_key(process):
        _, extra = process({"prompt": "", "multi_modal_data": {"image": [np.zeros(1)]}}, None)
        return extra["multimodal_input"].multimodal_hashes

    config = tmp_path / "preprocessor_config.json"
    config.write_text('{"do_normalize":true}')
    original = processor()
    first = image_key(original)
    monkeypatch.setattr("transformers.__version__", "99.0.0")
    monkeypatch.setattr("tensorrt_llm.version.__version__", "99.0.0")
    alias = tmp_path / "other-mount"
    alias.symlink_to(tmp_path, target_is_directory=True)
    assert image_key(processor(alias)) == first
    # A config loaded from a hub snapshot carries its commit; the files decide.
    snapshot = SimpleNamespace(_commit_hash="0123abcd")
    assert image_key(processor(config=snapshot)) == first
    assert image_key(processor(_use_fast=False)) != first
    assert image_key(processor(get_cache_fingerprint=lambda: b"custom settings")) != first
    config.write_text('{"do_normalize":false}')
    assert image_key(original) == first
    assert image_key(processor()) != first


_IMAGE, _IMAGE_1 = ("image", 0), ("image", 1)
_VIDEO, _VIDEO_1 = ("video", 0), ("video", 1)
_AUDIO = ("audio", 0)


@pytest.mark.parametrize(
    "ids,refs,counts,options,expected",
    [
        # Distinct markers can recover a different prompt order from grouped inputs.
        (
            [6, 6, 0, 7, 0, 5],
            [_IMAGE, _VIDEO, _AUDIO],
            None,
            {"ordered": False},
            [(_VIDEO, [(0, 2)]), (_IMAGE, [(3, 1)]), (_AUDIO, [(5, 1)])],
        ),
        (
            [7, 7, 0, 7],
            [_VIDEO, _IMAGE],
            [2, 1],
            {"video_token_id": 7},
            [(_VIDEO, [(0, 2)]), (_IMAGE, [(3, 1)])],
        ),
        ([7, 1, 7], [_IMAGE, _VIDEO], None, {"video_token_id": 7, "ordered": False}, None),
        (
            [6, 6, 1, 6, 1, 6, 6],
            [_VIDEO, _VIDEO_1],
            [3, 2],
            {},
            [(_VIDEO, [(0, 2), (3, 1)]), (_VIDEO_1, [(5, 2)])],
        ),
        ([0, 7, 7, 7], [_IMAGE, _IMAGE_1], [1, 2], {}, [(_IMAGE, [(1, 1)]), (_IMAGE_1, [(2, 2)])]),
        ([6], [_IMAGE], [1], {}, None),
        ([6, 1, 6, 6], [_VIDEO, _VIDEO_1], None, {}, None),
        ([7, 7, 7], [_IMAGE, _IMAGE_1], None, {}, None),
        ([1, 2, 3], [], None, {}, None),
        ([1, 2, 3], [_IMAGE], [2], {}, None),
        # A detached framing token requires the producer's run counts, for
        # one image, for images that text separates and for a video.
        ([8, 1, 8, 7, 9], [_IMAGE], None, {}, None),
        ([8, 1, 8, 7, 9, 0, 8, 7, 9], [_IMAGE, _IMAGE_1], [1, 1], {}, None),
        ([9, 1, 8, 6, 9], [_VIDEO], None, {}, None),
        (
            [8, 1, 8, 7, 9],
            [_IMAGE],
            None,
            {"item_run_cu_offsets": [0, 2]},
            [(_IMAGE, [(0, 1), (2, 3)])],
        ),
        # With the token count of each run from the producer, a run ends after
        # that count. A framing token directly after it is text. An embedding
        # slot there, or a run shorter than its count, is not placed.
        (
            [8, 7, 9, 1, 8, 9, 9],
            [_IMAGE],
            [1],
            {"item_run_cu_offsets": [0, 2], "run_lengths": [3, 2]},
            [(_IMAGE, [(0, 3), (4, 2)])],
        ),
        (
            [8, 7, 9, 1, 8, 9, 7],
            [_IMAGE],
            None,
            {"item_run_cu_offsets": [0, 2], "run_lengths": [3, 2]},
            None,
        ),
        (
            [8, 7, 9, 1, 8],
            [_IMAGE],
            [1],
            {"item_run_cu_offsets": [0, 2], "run_lengths": [3, 2]},
            None,
        ),
        ([1, 7, 7, 8, 7, 9, 2], [_IMAGE], [3], {}, [(_IMAGE, [(1, 5)])]),
        (
            [0, 8, 7, 7, 8, 7, 0, 7, 8, 7, 7],
            [_IMAGE, _IMAGE_1],
            [3, 3],
            {},
            [(_IMAGE, [(1, 5)]), (_IMAGE_1, [(7, 4)])],
        ),
        (
            [8, 6, 9, 0, 8, 6, 9, 8, 7, 9],
            [_VIDEO, _IMAGE],
            [2, 1],
            {},
            [(_VIDEO, [(0, 3), (4, 3)]), (_IMAGE, [(7, 3)])],
        ),
        # Adjacent items meet where one closing touches the next opening. Items
        # that open in more than one way need a framing declaration.
        *[
            ([8, 7, *boundary, 7, 7, 9], [_IMAGE, _IMAGE_1], [1, 2], options, expected)
            for boundary, options, expected in (
                ([9, 8], {}, [(_IMAGE, [(0, 3)]), (_IMAGE_1, [(3, 4)])]),
                ([9, 10], {}, None),
                (
                    [9, 10],
                    {"framing": {"image": ([[8], [10]], [[9]])}},
                    [(_IMAGE, [(0, 3)]), (_IMAGE_1, [(3, 4)])],
                ),
                ([8, 9], {}, None),
                ([8], {}, None),
                ([9], {}, None),
                ([9, 9, 10], {}, None),
            )
        ],
        # An empty declared sequence is a side without a token: the item starts
        # at its first slot or ends at its last one, and a framing token typed
        # directly next to it stays text.
        (
            [9, 7, 7, 8, 7, 9, 8, 2],
            [_IMAGE],
            [3],
            {"framing": {"image": ([[]], [[9]])}},
            [(_IMAGE, [(1, 5)])],
        ),
        (
            [7, 9, 8, 7, 7, 9],
            [_IMAGE, _IMAGE_1],
            [1, 2],
            {"framing": {"image": ([[]], [[9]])}},
            [(_IMAGE, [(0, 2)]), (_IMAGE_1, [(3, 3)])],
        ),
        ([6, 6, 9, 2], [_VIDEO], None, {"framing": {"video": ([[]], [[]])}}, [(_VIDEO, [(0, 2)])]),
        # An item that lost its declared closing, as when the prompt was truncated
        # inside it, is not placed; the token typed before it does not close it.
        ([9, 7, 7, 8, 7], [_IMAGE], [3], {"framing": {"image": ([[]], [[9]])}}, None),
        # So is an item whose closing was its only framing token: the prompt then
        # holds no framing token at all.
        ([7, 7], [_IMAGE], [2], {"framing": {"image": ([[]], [[9]])}}, None),
    ],
)
def test_item_spans_from_expanded_prompt(ids, refs, counts, options, expected):
    processor = _KwargsHashFakeProcessor(
        config=SimpleNamespace(
            image_token_id=7, video_token_id=options.get("video_token_id", 6), audio_token_id=5
        ),
        get_vocab_size=lambda: 12,
        get_mm_token_ids=lambda: torch.tensor([5, 6, 7]),
        get_mm_special_token_ids=lambda: torch.tensor([8, 9, 10, 11]),
        get_mm_framing_token_ids=lambda: options.get("framing", {}),
    )
    metadata = MultimodalItemMetadata(refs, output_embedding_lengths=counts)
    result = processor.find_mm_item_positions(
        ids,
        refs,
        metadata,
        ordered=options.get("ordered", True),
        item_run_cu_offsets=options.get("item_run_cu_offsets"),
        run_lengths=options.get("run_lengths"),
    )
    if expected is None:
        assert result is None
        return
    ordered_refs, layout = result
    offsets = layout.multimodal_item_run_cu_offsets
    assert offsets is not None
    assert layout.multimodal_run_positions is not None and layout.multimodal_run_lengths is not None
    runs = list(zip(layout.multimodal_run_positions, layout.multimodal_run_lengths, strict=True))
    assert [
        (ref, runs[a:b]) for ref, a, b in zip(ordered_refs, offsets[:-1], offsets[1:], strict=True)
    ] == expected
    assert layout.multimodal_positions == [spans[0][0] for _, spans in expected]
    assert layout.multimodal_lengths == [
        sum(length for _, length in spans) for _, spans in expected
    ]
    # Tokens 8 and above are framing tokens; the others are embedding slots.
    slots = [sum(t < 8 for pos, n in spans for t in ids[pos : pos + n]) for _, spans in expected]
    assert layout.multimodal_embedding_lengths == slots
    assert counts is None or counts == slots
    owned_ids = [
        token for _, spans in expected for pos, length in spans for token in ids[pos : pos + length]
    ]
    assert layout.special_token_offsets == [i for i, token in enumerate(owned_ids) if token >= 8]


def test_item_spans_reject_non_integer_token_ids():
    """Spans keep the integer check that the prompt layout made on every token."""
    processor = _KwargsHashFakeProcessor(
        config=SimpleNamespace(image_token_id=7),
        get_vocab_size=lambda: 12,
        get_mm_token_ids=lambda: torch.tensor([7]),
    )
    _, spans = processor.find_mm_item_positions([1, 7, 7, 2], [_IMAGE], None)
    assert spans.multimodal_run_positions == [1]
    with pytest.raises(TypeError, match="prompt_token_ids must contain only integers"):
        processor.find_mm_item_positions([1.0, 7.0, 7.0, 2.0], [_IMAGE], None)


def test_attached_embeddings_share_item_metadata_and_prompt_layout():
    """Sparse E/P inputs use the same params as local encoder results."""
    handles = [{"tensor_size": (3, 16)}]
    metadata = MultimodalItemMetadata([("video", 0)], output_embedding_lengths=[3])
    params = MultimodalParams.from_embeddings(
        handles,
        metadata,
        multimodal_lengths=[4],
        multimodal_positions=[1],
        multimodal_hashes=[[1, 2, 3, 4]],
        multimodal_item_run_cu_offsets=[0, 2],
        multimodal_run_positions=[1, 4],
        multimodal_run_lengths=[2, 2],
        special_token_offsets=[2],
    )

    assert params.item_metadata is metadata
    assert params.get_item_layout() == ((("video", 0),), (3,))
    assert params.multimodal_data["multimodal_embedding"] is handles
    assert "multimodal_embedding_lengths" not in params.multimodal_data
    assert params.multimodal_data["special_token_offsets"] == [2]
    assert params.multimodal_input.multimodal_positions == [1]
    assert params.multimodal_input.multimodal_lengths == [4]
    assert params.multimodal_input.multimodal_item_run_cu_offsets == [0, 2]
    assert params.multimodal_input.multimodal_run_positions == [1, 4]
    assert params.multimodal_input.multimodal_run_lengths == [2, 2]
    assert params.encoder_state is None
    assert params.encoder_event is None


@pytest.mark.parametrize("modality", ["image", "video", "audio"])
def test_attached_embeddings_accept_tensors_without_cache_hashes(modality):
    embedding = torch.ones(3, 16)
    params = MultimodalParams.from_embeddings(
        [embedding],
        MultimodalItemMetadata([(modality, 0)], output_embedding_lengths=[3]),
        multimodal_positions=[1],
        multimodal_lengths=[3],
    )

    assert params.multimodal_input is None
    assert params.item_metadata.item_refs == ((modality, 0),)
    assert params.multimodal_data["multimodal_embedding"][0] is embedding
    assert params.item_metadata.encoder_token_lengths is None


@pytest.mark.parametrize("with_hashes", [False, True])
@pytest.mark.parametrize(
    "updates,match",
    [
        ({"multimodal_positions": [-1]}, "non-negative"),
        ({"multimodal_positions": []}, "length|align"),
        ({"multimodal_lengths": [0]}, "positive"),
        ({"multimodal_run_lengths": [2]}, "sum"),
        ({"special_token_offsets": [-1]}, "non-negative"),
        ({"embeddings": []}, "align"),
    ],
)
def test_attached_embeddings_validate_prompt_and_item_alignment(with_hashes, updates, match):
    kwargs = dict(
        embeddings=[{"tensor_size": (3, 16)}],
        item_metadata=MultimodalItemMetadata([("audio", 0)], output_embedding_lengths=[3]),
        multimodal_positions=[1],
        multimodal_lengths=[3],
        multimodal_item_run_cu_offsets=[0, 1],
        multimodal_run_positions=[1],
        multimodal_run_lengths=[3],
    )
    if with_hashes:
        kwargs["multimodal_hashes"] = [[1] * 8]
    kwargs.update(updates)
    with pytest.raises(ValueError, match=match):
        MultimodalParams.from_embeddings(**kwargs)


def test_multimodal_input_rejects_invalid_prompt_spans():
    """Prompt span validation rejects negative starts and zero lengths."""
    with pytest.raises(ValueError, match="multimodal_positions must be non-negative"):
        MultimodalInput.from_components([[1, 2, 3, 4]], [-1], [1])

    with pytest.raises(ValueError, match="multimodal_lengths must be positive"):
        MultimodalInput.from_components([[1, 2, 3, 4]], [0], [0])


def test_runtime_data_cumsum_math_simplest():
    """All-True mask, full request, no cache."""
    is_embed = torch.ones(5, dtype=torch.bool)
    rt = MultimodalRuntimeData(
        past_seen_token_num=0,
        chunk_end_pos=5,
        embed_mask_cumsum=is_embed.cumsum(0, dtype=torch.int64),
    )
    assert rt.num_cached_mm_tokens == 0
    assert rt.num_mm_tokens_in_chunk == 5
    assert rt.total_embeds_in_request == 5


def test_runtime_data_cumsum_math_partial_chunk():
    """Chunk ends before end of mask."""
    is_embed = torch.tensor([True, True, False, True, True, False, True])
    rt = MultimodalRuntimeData(
        past_seen_token_num=0,
        chunk_end_pos=4,
        embed_mask_cumsum=is_embed.cumsum(0, dtype=torch.int64),
    )
    assert rt.num_cached_mm_tokens == 0
    assert rt.num_mm_tokens_in_chunk == 3
    assert rt.total_embeds_in_request == 5


def test_runtime_data_cumsum_math_partial_cache():
    """past_seen_token_num > 0: cached counts embeds before watermark."""
    is_embed = torch.tensor([True, True, False, True, True, False, True])
    rt = MultimodalRuntimeData(
        past_seen_token_num=3,
        chunk_end_pos=7,
        embed_mask_cumsum=is_embed.cumsum(0, dtype=torch.int64),
    )
    assert rt.num_cached_mm_tokens == 2
    assert rt.num_mm_tokens_in_chunk == 3
    assert rt.total_embeds_in_request == 5


def test_runtime_data_cumsum_math_with_specials_mistral_shape():
    """Chunk boundary inside a unit with inline special (Mistral-shape)."""
    # [text, img, img, special, img, img, img, text]
    is_embed = torch.tensor([False, True, True, False, True, True, True, False])
    cumsum = is_embed.cumsum(0, dtype=torch.int64)

    rt0 = MultimodalRuntimeData(past_seen_token_num=0, chunk_end_pos=5, embed_mask_cumsum=cumsum)
    assert rt0.num_cached_mm_tokens == 0
    assert rt0.num_mm_tokens_in_chunk == 3
    assert rt0.total_embeds_in_request == 5

    rt1 = MultimodalRuntimeData(past_seen_token_num=5, chunk_end_pos=8, embed_mask_cumsum=cumsum)
    assert rt1.num_cached_mm_tokens == 3
    assert rt1.num_mm_tokens_in_chunk == 2
    assert rt1.total_embeds_in_request == 5


def test_runtime_data_requires_cumsum():
    """embed_mask_cumsum is required."""
    with pytest.raises(TypeError):
        # pyrefly: ignore [missing-argument]
        MultimodalRuntimeData(past_seen_token_num=0, chunk_end_pos=5)


def test_normalized_params_keep_one_order_and_output_length_record():
    refs = [("audio", 0), ("image", 0)]
    costs = [4, 8]
    rows = [2, 3]
    metadata = MultimodalItemMetadata(refs, costs, rows)
    data = {
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata,
    }
    params = MultimodalParams(
        multimodal_data=data,
    )
    refs.reverse()
    costs[0] = 100
    rows[0] = 100

    assert params.item_metadata is metadata
    assert "multimodal_embedding_lengths" not in data
    assert metadata.item_refs == (("audio", 0), ("image", 0))
    assert metadata.encoder_token_lengths == (4, 8)
    assert metadata.output_embedding_lengths == (2, 3)
    with pytest.raises(TypeError):
        metadata.output_embedding_lengths[0] = 100
    with pytest.raises(AttributeError):
        metadata.encoder_token_lengths = (100, 8)


def test_params_do_not_infer_item_layout_from_raw_buckets():
    params = MultimodalParams(multimodal_data={"audio": {}, "image": {}})
    assert params.item_metadata is None
    assert params.get_item_layout() == ((), ())
