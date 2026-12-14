# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast

from tensorrt_llm._torch.configs.nemotron_shortcut import (
    NemotronShortcutConfig,
    NemotronShortcutTextConfig,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.input_processor import (
    ShortcutInputProcessor,
    load_vision_normalization,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.vision import (
    _PROJECTOR_PREFIX,
    _VIDEO_PATCH_PREFIX,
    _VISION_PREFIX,
    ShortcutVisionFrontend,
    fuse_video_template,
)
from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
    EncoderGroup,
    encode_multimodal_by_groups,
)
from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config
from tensorrt_llm.inputs.model_config import resolve_top_level_model_type
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalItemPartition,
    MultimodalParams,
    select_multimodal_fields,
)
from tensorrt_llm.inputs.multimodal_data import VideoData
from tensorrt_llm.inputs.registry import create_input_processor, create_input_processor_with_hash
from tensorrt_llm.inputs.utils import retrieve_multimodal_placeholder
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.tokenizer import TransformersTokenizer

pytestmark = pytest.mark.cpu_only


def test_video_retention_preserves_timestamps_and_empty_rows():
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.vision import fuse_video_template

    # Only the bottom right patch changes in frame two. The first frame survives intact.
    projected = torch.tensor([[1.0, 0.0]] * 7 + [[-1.0, 0.0]])
    text = torch.arange(18, dtype=torch.float32).reshape(9, 2)
    patch, row_end, frame_end, timestamp = 1, 2, 3, 4
    frame = [patch, patch, row_end, patch, patch, frame_end]
    result = fuse_video_template(
        projected, (2, 4, 4), 2, 0.375, [*frame, timestamp, *frame], text.__getitem__
    )
    expected = torch.stack(
        [
            projected[0],
            projected[1],
            text[row_end],
            projected[2],
            projected[3],
            text[frame_end],
            text[timestamp],
            text[row_end],
            projected[7],
            text[frame_end],
        ]
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def _make_processor(
    tmp_path: Path,
    *,
    vision_gpu_normalize: bool = False,
    image_mean: Any = (0, 0, 0),
    image_std: Any = (1, 1, 1),
) -> ShortcutInputProcessor:
    tags = ["<nemo:img>", "<row>", "<end>"]
    vocab = ["<unk>", *tags]
    backend = Tokenizer(
        models.WordLevel({token: i for i, token in enumerate(vocab)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", extra_special_tokens=tags
    )
    spec = {
        "image_token": tags[0],
        "image_break_token": tags[1],
        "image_end_token": tags[2],
        "patch_size": 2,
        "spatial_merge_size": 2,
        "image_processor": {
            "patch_size": {"width": 4, "height": 4},
            "size": {"longest_edge": 8},
            "do_resize": True,
            "do_rescale": True,
            "do_normalize": True,
            "rescale_factor": 1 / 255,
            "image_mean": image_mean,
            "image_std": image_std,
        },
    }
    (tmp_path / "processor_config.json").write_text(json.dumps(spec))
    config = NemotronShortcutConfig(dtype="bfloat16", image_token_id=1)
    return ShortcutInputProcessor(
        str(tmp_path),
        config,
        TransformersTokenizer(tokenizer),
        vision_gpu_normalize=vision_gpu_normalize,
    )


def _enable_video(processor: ShortcutInputProcessor) -> None:
    processor._supports_video = True

    class VideoPromptProcessor:
        def get_video_prompt(
            self, timestamps, temporal_patch_size: int, frame_size: tuple[int, int]
        ) -> str:
            assert temporal_patch_size == 1
            return processor._image_block(*frame_size) * len(timestamps)

    processor._video_prompt_processor = VideoPromptProcessor()


@pytest.fixture
def processor(tmp_path: Path) -> ShortcutInputProcessor:
    return _make_processor(tmp_path)


def test_image_grid_and_rgb_compositing(processor: ShortcutInputProcessor) -> None:
    transparent = Image.new("RGBA", (3, 7), (255, 0, 0, 0))
    opaque = Image.new("RGB", (8, 4), (0, 0, 0))
    ids, extra = processor(
        {"prompt": "<nemo:img><nemo:img>", "multi_modal_data": {"image": [transparent, opaque]}},
        SamplingParams(),
    )
    assert ids == [1, 2, 1, 3, 1, 1, 3]
    data = extra["multimodal_data"]
    metadata = data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert metadata.item_refs == (("image", 0), ("image", 1))
    assert metadata.encoder_token_lengths == (8, 8) and metadata.output_embedding_lengths == (2, 2)
    assert data["image"]["image_sizes"] == [(8, 4), (4, 8)]
    patches = data["image"]["patches"]
    assert patches.dtype == torch.bfloat16 and patches.shape == (16, 12)
    torch.testing.assert_close(patches[:8], torch.ones_like(patches[:8]))
    assert patches[8:].count_nonzero() == 0
    with pytest.raises(ValueError, match="Unsupported Shortcut media"):
        processor({"prompt": "", "multi_modal_data": {"video": []}}, SamplingParams())

    # Hashing stays enabled after a bad request, skips empty lists, and handles bare tensors.
    process = create_input_processor_with_hash(processor)
    with pytest.raises(ValueError, match="corresponding prompt placeholder"):
        process(
            {"prompt": "<nemo:img>", "multi_modal_data": {"image": [transparent, opaque]}},
            SamplingParams(),
        )
    assert processor.multimodal_hashing_supported is True
    assert process(
        {"prompt": "<end>", "multi_modal_data": {"image": []}},
        SamplingParams(add_special_tokens=False),
    ) == process({"prompt": "<end>"}, SamplingParams(add_special_tokens=False))
    _, bare = process(
        {"prompt": "<nemo:img>", "multi_modal_data": {"image": torch.zeros(3, 4, 4)}},
        SamplingParams(),
    )
    _, img_a = process(
        {
            "prompt": "<nemo:img>",
            "multi_modal_data": {"image": Image.new("RGB", (4, 4), (0, 0, 0))},
        },
        SamplingParams(),
    )
    _, img_b = process(
        {
            "prompt": "<nemo:img>",
            "multi_modal_data": {"image": Image.new("RGB", (4, 4), (9, 9, 9))},
        },
        SamplingParams(),
    )
    assert bare["multimodal_input"].multimodal_hashes
    assert (
        img_a["multimodal_input"].multimodal_hashes != img_b["multimodal_input"].multimodal_hashes
    )

    # Truncation runs on a private tokenizer copy without mutating the shared backend.
    truncated, _ = processor(
        {"prompt": "<end> <end> <end>"},
        SamplingParams(add_special_tokens=False, truncate_prompt_tokens=2),
    )
    assert len(truncated) == 2
    assert processor.tokenizer.tokenizer.backend_tokenizer.truncation is None


def test_typed_image_delimiter_stays_out_of_the_item(processor: ShortcutInputProcessor) -> None:
    # An image break or image end token typed directly next to an image is text.
    ids, extra = create_input_processor_with_hash(processor)(
        {
            "prompt": "<end> <nemo:img> <row>",
            "multi_modal_data": {"image": [Image.new("RGB", (4, 8))]},
        },
        SamplingParams(add_special_tokens=False),
    )
    assert ids == [3, 1, 2, 1, 3, 2]
    identity = extra["multimodal_input"]
    assert identity.multimodal_positions == [1] and identity.multimodal_lengths == [4]
    # With EVS a video is embedding slots only, so no token closes it either.
    processor.video_pruning_rate = 0.5
    video = [("video", 0)]
    _, layout = processor.find_mm_item_positions([1, 1, 3], video, MultimodalItemMetadata(video))
    assert layout.multimodal_positions == [0] and layout.multimodal_lengths == [2]


def test_image_that_lost_its_end_token_is_rejected(processor: ShortcutInputProcessor) -> None:
    # An 8 x 4 image is one line of patches without an image break token, so
    # the end token is its only framing token. Truncation that cuts it keeps
    # both embedding slots of an image that never ends.
    process = create_input_processor_with_hash(processor)
    request = {"prompt": "<nemo:img>", "multi_modal_data": {"image": [Image.new("RGB", (8, 4))]}}
    ids, _ = process(request, SamplingParams(add_special_tokens=False))
    assert ids == [1, 1, 3]
    with pytest.raises(ValueError, match="cannot place the media items"):
        process(request, SamplingParams(add_special_tokens=False, truncate_prompt_tokens=2))


def test_patch_order_follows_learned_merge(processor: ShortcutInputProcessor) -> None:
    image = torch.arange(64, dtype=torch.float32).view(1, 8, 8) / 64
    patches, size = processor.preprocess_image(image)
    assert size == (8, 8)
    # Top-left pixels of the four patches in each tile, in raster tile order.
    expected = [0, 2, 16, 18, 4, 6, 20, 22, 32, 34, 48, 50, 36, 38, 52, 54]
    assert (patches[:, 0] * 64).tolist() == expected
    assert patches[0, :4].tolist() == [0, 1 / 64, 8 / 64, 9 / 64]


def test_input_processor_preserves_video_pruning_positional_slot(
    tmp_path: Path, processor: ShortcutInputProcessor
) -> None:
    config = NemotronShortcutConfig(dtype="bfloat16", image_token_id=1, video_temporal_patch_size=1)
    positional = ShortcutInputProcessor(
        str(tmp_path), config, processor.tokenizer, True, False, 0.5
    )
    assert positional.video_pruning_rate == 0.5
    assert positional._vision_gpu_normalize is False

    enabled = ShortcutInputProcessor(
        str(tmp_path), config, processor.tokenizer, vision_gpu_normalize=True
    )
    assert enabled._vision_gpu_normalize is True


def test_load_vision_normalization_reads_checkpoint_processor_config(
    tmp_path: Path, processor: ShortcutInputProcessor
) -> None:
    assert load_vision_normalization(tmp_path) == processor._vision_normalization
    empty = tmp_path / "empty"
    empty.mkdir()
    assert load_vision_normalization(empty) is None


def test_scalar_vision_normalization_statistics(tmp_path: Path) -> None:
    from tensorrt_llm._torch.models.modeling_multimodal_utils import VisionNormalization

    cpu_processor = _make_processor(tmp_path, image_mean=0.5, image_std=0.5)
    assert load_vision_normalization(tmp_path) == VisionNormalization(
        rescale_factor=1 / 255,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        out_dtype=torch.bfloat16,
        compute_dtype=torch.float32,
    )
    gpu_processor = _make_processor(
        tmp_path, vision_gpu_normalize=True, image_mean=0.5, image_std=0.5
    )
    image = Image.new("RGB", (4, 4), (0, 128, 255))

    _, cpu_extra = cpu_processor(
        {"prompt": "<nemo:img>", "multi_modal_data": {"image": image}}, SamplingParams()
    )
    _, gpu_extra = gpu_processor(
        {"prompt": "<nemo:img>", "multi_modal_data": {"image": image}}, SamplingParams()
    )

    cpu_patches = cpu_extra["multimodal_data"]["image"]["patches"]
    gpu_data = gpu_extra["multimodal_data"]["image"]
    assert cpu_patches.dtype == torch.bfloat16
    assert gpu_data["patches"].dtype == torch.uint8
    packed = _initialized_frontend().build_batched_input(
        [MultimodalParams(multimodal_data=gpu_extra["multimodal_data"])]
    )
    assert packed["patches"].dtype == torch.bfloat16
    torch.testing.assert_close(packed["patches"], cpu_patches, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("height", "width", "image_mean", "image_std"),
    [
        pytest.param(4, 4, (0, 0, 0), (1, 1, 1), id="single_tile_identity"),
        pytest.param(8, 4, (0.1, 0.5, 0.9), (0.2, 0.4, 0.8), id="multi_tile_asymmetric_rgb"),
    ],
)
def test_gpu_normalized_image_payload_matches_cpu_normalization(
    tmp_path: Path,
    height: int,
    width: int,
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
) -> None:
    from tensorrt_llm._torch.models.modeling_multimodal_utils import VisionNormalization

    gpu_processor = _make_processor(
        tmp_path, vision_gpu_normalize=True, image_mean=image_mean, image_std=image_std
    )
    rgb = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
    image = Image.fromarray(rgb, "RGB")
    _, extra = gpu_processor(
        {"prompt": "<nemo:img>", "multi_modal_data": {"image": image}}, SamplingParams()
    )
    payload = extra["multimodal_data"]
    data = payload["image"]
    metadata = payload[MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert data["patches"].dtype == torch.uint8
    assert isinstance(data["vision_normalization"], VisionNormalization)
    assert metadata.input_partitions["image"]["vision_normalization"].is_shared

    frontend = _initialized_frontend()
    packed = frontend.build_batched_input([MultimodalParams(multimodal_data=payload)])
    cpu_patches, _ = _make_processor(
        tmp_path, image_mean=image_mean, image_std=image_std
    ).preprocess_image(image)
    assert packed["image_sizes"] == [(height, width)]
    assert torch.isfinite(packed["patches"]).all() and torch.isfinite(cpu_patches).all()
    actual_bits = packed["patches"].view(torch.int16).to(torch.int32)
    expected_bits = cpu_patches.view(torch.int16).to(torch.int32)
    actual_ordered = torch.where(actual_bits < 0, -(actual_bits & 0x7FFF), actual_bits)
    expected_ordered = torch.where(expected_bits < 0, -(expected_bits & 0x7FFF), expected_bits)
    assert (actual_ordered - expected_ordered).abs().max().item() <= 1


def test_gpu_normalization_falls_back_for_float_tensor_images(tmp_path: Path) -> None:
    gpu_processor = _make_processor(tmp_path, vision_gpu_normalize=True)
    pil = Image.new("RGB", (4, 4), (16, 32, 48))
    tensor = torch.rand(3, 4, 4)

    _, single = gpu_processor(
        {"prompt": "<nemo:img>", "multi_modal_data": {"image": tensor}}, SamplingParams()
    )
    _, mixed = gpu_processor(
        {
            "prompt": "<nemo:img><nemo:img>",
            "multi_modal_data": {"image": [pil, tensor]},
        },
        SamplingParams(),
    )
    for extra in (single, mixed):
        data = extra["multimodal_data"]["image"]
        assert data["patches"].dtype == torch.bfloat16
        assert "vision_normalization" not in data
        assert (
            "vision_normalization"
            not in extra["multimodal_data"][MULTIMODAL_ENCODER_ITEM_METADATA_KEY].input_partitions[
                "image"
            ]
        )


def test_gpu_normalized_video_payload_survives_item_selection(tmp_path: Path) -> None:
    gpu_processor = _make_processor(tmp_path, vision_gpu_normalize=True)
    _enable_video(gpu_processor)
    frames = [Image.new("RGB", (4, 4), (16 * i, 8, 4)) for i in range(2)]
    video = VideoData(frames=frames, metadata={"fps": 2, "frames_indices": [0, 1]})
    _, extra = gpu_processor(
        {"prompt": "<nemo:video>", "multi_modal_data": {"video": [video]}}, SamplingParams()
    )
    payload = extra["multimodal_data"]
    data = payload["video"]
    metadata = payload[MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert data["patches"].dtype == torch.uint8
    assert "vision_normalization" in data

    selected_metadata = metadata.select([0])
    selected_data = select_multimodal_fields(data, selected_metadata.input_partitions["video"], [0])
    assert selected_data["vision_normalization"] is data["vision_normalization"]
    selected_payload = {
        "video": selected_data,
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY: selected_metadata,
    }
    frontend = _initialized_frontend()
    packed = frontend.build_batched_input([MultimodalParams(multimodal_data=selected_payload)])
    assert packed["patches"].dtype == torch.bfloat16
    assert packed["video_specs"] == [((4, 4), 2, [], 0.0)]
    cpu_processor = _make_processor(tmp_path)
    expected = torch.cat([cpu_processor.preprocess_image(frame)[0] for frame in frames])
    torch.testing.assert_close(packed["patches"], expected, rtol=0, atol=0)


def test_gpu_normalization_falls_back_for_mixed_video_frames(tmp_path: Path) -> None:
    cpu_processor = _make_processor(tmp_path)
    gpu_processor = _make_processor(tmp_path, vision_gpu_normalize=True)
    _enable_video(gpu_processor)
    frames = [
        Image.new("RGB", (4, 4), (16, 32, 48)),
        torch.full((3, 4, 4), 0.25, dtype=torch.float32),
    ]
    video = VideoData(frames=frames, metadata={"fps": 2, "frames_indices": [0, 1]})

    _, extra = gpu_processor(
        {"prompt": "<nemo:video>", "multi_modal_data": {"video": [video]}}, SamplingParams()
    )

    payload = extra["multimodal_data"]
    data = payload["video"]
    metadata = payload[MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert data["patches"].dtype == torch.bfloat16
    assert "vision_normalization" not in data
    assert "vision_normalization" not in metadata.input_partitions["video"]
    expected = torch.cat([cpu_processor.preprocess_image(frame)[0] for frame in frames])
    torch.testing.assert_close(data["patches"], expected, rtol=0, atol=0)


def test_uint8_patches_require_vision_normalization() -> None:
    frontend = _initialized_frontend()
    patches = torch.zeros((4, 12), dtype=torch.uint8)
    with pytest.raises(ValueError, match="require VisionNormalization"):
        frontend.build_batched_input([_param("image", patches)])
    with pytest.raises(ValueError, match="normalized to bfloat16"):
        frontend.encode_tower_batched(patches, [(1, 2, 2)], [4])


def test_video_frame_limit(processor: ShortcutInputProcessor) -> None:
    frames = [Image.new("RGB", (4, 4))] * 65
    with pytest.raises(ValueError, match="at most 64 frames"):
        processor.get_num_tokens_per_video(video=frames, video_metadata={"fps": 2})


def test_pruning_rate_changes_the_cache_fingerprint(processor: ShortcutInputProcessor) -> None:
    # EVS changes the retained video patches, so it is part of every item digest.
    without_evs = processor.get_cache_fingerprint()
    processor.video_pruning_rate = 0.5
    assert processor.get_cache_fingerprint() != without_evs


def test_chat_placeholder_and_disabled_encoder(
    processor: ShortcutInputProcessor, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.multimodal import (
        ShortcutBf16ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.pyexecutor.engine.multimodal import _validate_multimodal_input
    from tensorrt_llm.mapping import Mapping

    path = Path(processor.model_path)
    config = NemotronShortcutConfig(
        vision_config={},
        dtype="bfloat16",
        image_token_id=1,
        video_temporal_patch_size=2,
        separate_video_embedder=True,
    )
    config.save_pretrained(path)
    chat_config = load_pretrained_config(str(path))
    assert chat_config.media_config["video_temporal_patch_size"] == 2
    assert chat_config.media_config["separate_video_embedder"] is True
    enabled = create_input_processor(str(path), processor.tokenizer)
    assert isinstance(enabled, ShortcutInputProcessor)
    assert not enabled._vision_gpu_normalize
    gpu_enabled = create_input_processor(str(path), processor.tokenizer, vision_gpu_normalize=True)
    assert isinstance(gpu_enabled, ShortcutInputProcessor)
    assert gpu_enabled._vision_gpu_normalize
    model_type = resolve_top_level_model_type(chat_config)
    assert retrieve_multimodal_placeholder(model_type, "image", 1) == "<nemo:img>"

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            multi_processor_count=1, major=10, minor=3, name="NVIDIA GB300"
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    text = NemotronShortcutTextConfig(
        dtype=torch.bfloat16,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        index_topk=16,
        index_head_dim=64,
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_head_dim=32,
        gdp_key_head_dim=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=32,
        block_types=["shortcut_moe_attn"],
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
    )
    text.media_config = {"vision_config": {}, "image_token_id": 1}
    model_config = ModelConfig(
        pretrained_config=text,
        disable_mm_encoder=True,
        modeling_v2_target=ShortcutBf16ForConditionalGenerationV2,
        mapping=Mapping(world_size=1, tp_size=1, moe_tp_size=1, moe_ep_size=1),
    )
    model = ShortcutBf16ForConditionalGenerationV2(model_config)

    assert not model.mm_encoders
    assert model.multimodal_data_device_paths == ["image.patches", "video.patches"]
    assert model.embedding_dim == text.hidden_size
    assert model.embedding_dtype == torch.bfloat16
    assert model.text_embedding_layer.weight is model.llm.model.w["embed"]
    embed = model.llm.model.w["embed"]
    with torch.no_grad():
        embed.copy_(
            torch.arange(embed.numel(), dtype=torch.float32).reshape(embed.shape).to(embed.dtype)
        )
    assert model.text_embedding_layer(torch.tensor([1])).shape == (1, text.hidden_size)
    assert model.llm.model.supports_prefill_cuda_graph is True
    text_only = model.prepare_breakable_cuda_graph_inputs({"input_ids": torch.tensor([1, 2])})
    assert text_only["input_ids"] is None
    torch.testing.assert_close(
        text_only["inputs_embeds"], model.text_embedding_layer(torch.tensor([1, 2]))
    )
    fused = torch.randn(3, text.hidden_size, dtype=torch.bfloat16)
    fused_inputs = model.prepare_breakable_cuda_graph_inputs(
        {"input_ids": torch.tensor([1, 2, 3]), "inputs_embeds": fused}
    )
    assert fused_inputs["input_ids"] is None
    assert fused_inputs["inputs_embeds"] is fused
    assert model.multimodal_token_ids.tolist() == [1]
    assert model.lora_owner.module_path == "llm.model"
    assert model.requires_kv_cache_manager_v2()
    assert model.set_guided_decoder(object()) is False

    loaded = []
    monkeypatch.setattr(model.llm, "load_weights", loaded.append)
    model.load_weights(
        {
            "model.vision_tower.patch_conv.weight": object(),
            "model.multi_modal_projector.linear_1.weight": object(),
            "model.video_patch_conv.weight": object(),
            "model.language_model.layers.0.input_layernorm.weight": object(),
        }
    )
    assert len(loaded) == 1
    assert list(loaded[0]) == ["model.language_model.layers.0.input_layernorm.weight"]

    replacement = torch.nn.Parameter(torch.zeros_like(model.llm.model.w["embed"]))
    model.llm.model.w["embed"] = replacement
    assert model.text_embedding_layer.weight is replacement
    assert list(model.llm.model.embed_tokens.parameters()) == []

    raw_ids = torch.tensor([1, 2, 3], dtype=torch.int32)
    position_ids = torch.tensor([0, 1, 2], dtype=torch.int32)
    inputs_embeds = torch.zeros((3, text.hidden_size), dtype=torch.bfloat16)
    seen_decoder = {}
    seen_worker = {}

    def fake_decoder(**kw):
        seen_decoder.update(kw)
        return torch.zeros((kw["inputs_embeds"].shape[0], text.hidden_size), dtype=torch.bfloat16)

    monkeypatch.setattr(model.llm.model, "forward", fake_decoder)
    monkeypatch.setattr(
        model.llm.logits_processor,
        "forward",
        lambda *_args, **_kw: torch.zeros((1, text.vocab_size), dtype=torch.float32),
    )
    monkeypatch.setattr(
        model.llm,
        "spec_worker",
        lambda **kw: seen_worker.update(kw) or kw["logits"],
    )
    model.forward(
        SimpleNamespace(num_contexts=1, num_generations=0, padded_num_tokens=None),
        input_ids=raw_ids,
        position_ids=position_ids,
        inputs_embeds=inputs_embeds,
        spec_metadata=SimpleNamespace(gather_ids=torch.tensor([2])),
    )
    assert seen_decoder["input_ids"] is None
    assert seen_decoder["inputs_embeds"] is inputs_embeds
    assert seen_worker["input_ids"] is raw_ids

    padded_ids = torch.tensor([1, 2, 3, 0], dtype=torch.int32)
    padded_pos = torch.tensor([0, 1, 2, 0], dtype=torch.int32)
    padded_embeds = torch.zeros((4, text.hidden_size), dtype=torch.bfloat16)
    seen_worker.clear()
    model.forward(
        SimpleNamespace(num_contexts=1, num_generations=0, num_tokens=3, padded_num_tokens=4),
        input_ids=padded_ids,
        position_ids=padded_pos,
        inputs_embeds=padded_embeds,
        spec_metadata=SimpleNamespace(gather_ids=torch.tensor([2])),
    )
    assert torch.equal(seen_worker["input_ids"], padded_ids[:3])
    assert torch.equal(seen_worker["position_ids"], padded_pos[:3])
    assert seen_worker["hidden_states"].shape[0] == 3

    for kind in ("image", "video"):
        with pytest.raises(ValueError, match=f"no local multimodal encoder for {kind}"):
            _validate_multimodal_input(model, {kind: {}})


def test_routed_targets_opt_in_to_multimodal_breakable_cuda_graphs() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.multimodal import (
        ShortcutBf16ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.multimodal import (
        ShortcutBf16Sm90ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_10x__default.multimodal import (
        ShortcutMxfp8ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.multimodal import (
        ShortcutMxfp8Sm90ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.multimodal import (
        ShortcutNvfp4ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.multimodal import (
        ShortcutNvfp4Sm90ForConditionalGenerationV2,
    )

    for cls in (
        ShortcutBf16ForConditionalGenerationV2,
        ShortcutBf16Sm90ForConditionalGenerationV2,
        ShortcutMxfp8ForConditionalGenerationV2,
        ShortcutMxfp8Sm90ForConditionalGenerationV2,
        ShortcutNvfp4ForConditionalGenerationV2,
        ShortcutNvfp4Sm90ForConditionalGenerationV2,
    ):
        assert vars(cls)["supports_multimodal_breakable_cuda_graph"] is True


def _encoder_dp_text_config(num_layers: int = 1) -> NemotronShortcutTextConfig:
    text = NemotronShortcutTextConfig(
        dtype=torch.bfloat16,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        index_topk=16,
        index_head_dim=64,
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_head_dim=32,
        gdp_key_head_dim=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=32,
        block_types=["shortcut_moe_attn"] * num_layers,
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
    )
    text.media_config = {
        "vision_config": _small_media_config().vision_config.to_dict(),
        "vision_feature_layer": -1,
        "multimodal_projector_bias": False,
        "projector_hidden_act": "gelu",
        "projector_norm_eps": 1e-5,
        "spatial_merge_size": 2,
        "image_token_id": 1,
    }
    return text


def _make_encoder_dp_model(
    rank: int,
    monkeypatch: pytest.MonkeyPatch,
    *,
    attention_dp: bool = False,
    disable_encoder: bool = False,
    pp_size: int = 1,
    encoder_dp_size: int | None = 2,
    encoder_cache_max_bytes: int | None = None,
):
    from types import SimpleNamespace

    import tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder as dec_mod
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.multimodal import (
        ShortcutBf16ForConditionalGenerationV2,
    )
    from tensorrt_llm.llmapi.llm_args import MultimodalConfig
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setattr(dec_mod, "allreduce_group_args", lambda mapping, strategy=0: {})
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=0: SimpleNamespace(
            multi_processor_count=1, major=10, minor=3, name="NVIDIA GB300"
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    model_config = ModelConfig(
        pretrained_config=_encoder_dp_text_config(num_layers=pp_size),
        mapping=Mapping(
            world_size=2 * pp_size,
            rank=rank,
            tp_size=2,
            pp_size=pp_size,
            moe_tp_size=2,
            moe_ep_size=1,
            enable_attention_dp=attention_dp,
        ),
        multimodal_config=MultimodalConfig(
            encoder_data_parallel_size=encoder_dp_size,
            **(
                {"encoder_cache_max_bytes": encoder_cache_max_bytes}
                if encoder_cache_max_bytes is not None
                else {}
            ),
        ),
        disable_mm_encoder=disable_encoder,
        modeling_v2_target=ShortcutBf16ForConditionalGenerationV2,
    )
    return ShortcutBf16ForConditionalGenerationV2(model_config)


def _initialize_shared_vision_weights(model) -> None:
    generator = torch.Generator().manual_seed(23)
    with torch.no_grad():
        for name, parameter in model.mm_encoders["vision"].w.items():
            base = (
                torch.ones(parameter.shape, dtype=torch.float32)
                if name == "ln_pre" or name.endswith("norm")
                else torch.zeros(parameter.shape, dtype=torch.float32)
            )
            noise = torch.randn(parameter.shape, generator=generator, dtype=torch.float32) * 0.02
            parameter.copy_((base + noise).to(torch.bfloat16))
    model.mm_encoders["vision"].cache_derived_state()


def test_encoder_data_parallel_splits_items_and_restores_prompt_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    models = [_make_encoder_dp_model(rank, monkeypatch) for rank in (0, 1)]
    for model in models:
        assert model._encoder_dp_configured is True
        layout = model.model_config._mm_encoder_parallel_layout
        assert layout is not None
        assert layout.dp_size == 2
        assert layout.tp_size == 1
        assert layout.distributes_items is True
        assert layout.collective is False
        _initialize_shared_vision_weights(model)

    generator = torch.Generator().manual_seed(31)

    def patches(rows: int) -> torch.Tensor:
        return torch.randn((rows, 12), generator=generator, dtype=torch.float32).to(torch.bfloat16)

    image_large = _param("image", patches(8), size=(4, 8))
    video = _param("video", patches(8), size=(4, 4), frames=2)
    image_small = _param("image", patches(4), size=(4, 4))
    params = [image_large, video, image_small]

    replicated = models[0].encode_multimodal_inputs(params)
    expected_local = [
        models[0].encode_multimodal_inputs([image_large, image_small]),
        models[1].encode_multimodal_inputs([video]),
    ]
    gathered = torch.cat(expected_local)
    expected_calls = [
        [((("image", 0),), (8,)), ((("image", 0),), (4,))],
        [((("video", 0),), (8,))],
    ]

    for rank, model in enumerate(models):
        calls = []
        group = model.mm_encoder_groups[0]
        original_builder = group.build_batched_input

        def build_batched_input(batch, original_builder=original_builder, calls=calls):
            calls.append(
                [
                    (param.item_metadata.item_refs, param.item_metadata.encoder_token_lengths)
                    for param in batch
                ]
            )
            return original_builder(batch)

        model.mm_encoder_groups = (replace(group, build_batched_input=build_batched_input),)

        def exchange(values, rank=rank):
            rows = [[0] * len(values) for _ in range(2)]
            rows[rank] = list(values)
            return rows

        def allgather(tensor, row_counts, rank=rank):
            assert row_counts == [3, 2]
            torch.testing.assert_close(tensor, expected_local[rank], rtol=0, atol=0)
            return gathered

        monkeypatch.setattr(model, "_exchange_encoder_status", exchange)
        monkeypatch.setattr(model, "_allgather_encoder_dp_output", allgather)
        output = model._run_multimodal_encoder(params)
        assert calls == [expected_calls[rank]]
        torch.testing.assert_close(output, replicated, rtol=0, atol=0)


def test_encoder_data_parallel_attention_dp_layout_and_disabled_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import _active_encoder_layout

    attention_dp_model = _make_encoder_dp_model(0, monkeypatch, attention_dp=True)
    layout = attention_dp_model.model_config._mm_encoder_parallel_layout
    assert layout is not None
    assert layout.dp_size == 2
    assert layout.tp_size == 1
    assert layout.distributes_items is False
    assert layout.collective is False

    disabled = _make_encoder_dp_model(0, monkeypatch, disable_encoder=True)
    assert disabled.model_config._mm_encoder_parallel_layout is None
    assert _active_encoder_layout(disabled) is None

    disabled_mismatch = _make_encoder_dp_model(
        0, monkeypatch, disable_encoder=True, encoder_dp_size=1
    )
    assert disabled_mismatch.model_config._mm_encoder_parallel_layout is None
    assert _active_encoder_layout(disabled_mismatch) is None

    pp1_stage = _make_encoder_dp_model(2, monkeypatch, pp_size=2, encoder_dp_size=2)
    assert not pp1_stage.mm_encoders
    assert pp1_stage.model_config._mm_encoder_parallel_layout is None
    assert _active_encoder_layout(pp1_stage) is None


def test_replicated_vision_frontend_rejects_encoder_tensor_parallelism() -> None:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.multimodal import (
        ShortcutBf16ForConditionalGenerationV2,
    )
    from tensorrt_llm.llmapi.llm_args import MultimodalConfig
    from tensorrt_llm.mapping import Mapping

    model_config = ModelConfig(
        pretrained_config=_encoder_dp_text_config(),
        mapping=Mapping(world_size=2, rank=0, tp_size=2, moe_tp_size=2, moe_ep_size=1),
        multimodal_config=MultimodalConfig(encoder_data_parallel_size=1),
        modeling_v2_target=ShortcutBf16ForConditionalGenerationV2,
    )
    with pytest.raises(ValueError, match="encoder_data_parallel_size == tensor_parallel_size"):
        ShortcutBf16ForConditionalGenerationV2(model_config)


def _small_media_config() -> NemotronShortcutConfig:
    text = NemotronShortcutTextConfig(hidden_size=8, dtype=torch.bfloat16)
    return NemotronShortcutConfig(
        text_config=text,
        vision_config={
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "head_dim": 4,
            "patch_size": 2,
            "image_size": 8,
            "num_channels": 3,
            "hidden_act": "silu",
            "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
        },
        vision_feature_layer=-1,
        multimodal_projector_bias=False,
        projector_hidden_act="gelu",
        projector_norm_eps=1e-5,
        spatial_merge_size=2,
        image_token_id=1,
        dtype=torch.bfloat16,
    )


def _param(
    modality: str,
    patches: torch.Tensor,
    *,
    size: tuple[int, int] = (4, 4),
    frames: int = 1,
    template: list[int] | None = None,
    rate: float = 0.0,
    output_length: int | None = None,
) -> MultimodalParams:
    rows_per_item = (size[0] // 4) * (size[1] // 4) * frames
    if output_length is None:
        output_length = rows_per_item
    if modality == "image":
        data = {"patches": patches, "image_sizes": [size]}
        partitions = {
            "patches": MultimodalItemPartition.packed([len(patches)]),
            "image_sizes": MultimodalItemPartition(),
        }
    else:
        data = {
            "patches": patches,
            "frame_sizes": [size],
            "templates": [template or []],
            "pruning_rate": rate,
        }
        partitions = {
            "patches": MultimodalItemPartition.packed([len(patches)]),
            "frame_sizes": MultimodalItemPartition(),
            "templates": MultimodalItemPartition(),
            "pruning_rate": MultimodalItemPartition.shared(),
        }
    metadata = MultimodalItemMetadata(
        [(modality, 0)],
        encoder_token_lengths=[len(patches)],
        output_embedding_lengths=[output_length],
        input_partitions={modality: partitions},
    )
    return MultimodalParams(
        multimodal_data={modality: data, MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata}
    )


def _initialized_frontend():
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.vision import (
        ShortcutVisionFrontend,
    )

    frontend = ShortcutVisionFrontend(_small_media_config())
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, parameter in frontend.w.items():
            base = (
                torch.ones(parameter.shape, dtype=torch.float32)
                if name == "ln_pre" or name.endswith("norm")
                else torch.zeros(parameter.shape, dtype=torch.float32)
            )
            noise = torch.randn(parameter.shape, generator=generator, dtype=torch.float32) * 0.05
            parameter.copy_((base + noise).to(torch.bfloat16))
    frontend.cache_derived_state()
    return frontend


def _sequential_features(
    frontend,
    modality: str,
    patches: torch.Tensor,
    size: tuple[int, int],
    *,
    frames: int = 1,
    template: list[int] | None = None,
    rate: float = 0.0,
    embedding=None,
) -> torch.Tensor:
    rows_per_frame = (size[0] // 2) * (size[1] // 2)
    features = torch.cat(
        [
            frontend.project(frontend.encode_tower(frame, size))
            for frame in patches.split(rows_per_frame)
        ],
        dim=0,
    )
    if modality == "video" and template:
        from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.vision import (
            fuse_video_template,
        )

        h, w = (edge // 2 for edge in size)
        features = fuse_video_template(
            features, (frames, h, w), frontend.merge_size, rate, template, embedding.forward
        )
    return features


def test_grouped_encoding_restores_prompt_order() -> None:
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
        EncoderGroup,
        encode_multimodal_by_groups,
    )

    frontend = _initialized_frontend()
    embedding = torch.nn.Embedding(8, 8, dtype=torch.bfloat16)
    frontend.set_text_embedding(embedding)
    assert frontend._text_embedding == embedding.forward
    assert all(module is not embedding for module in frontend.modules())

    generator = torch.Generator().manual_seed(11)
    image1_patches = torch.randn((4, 12), generator=generator, dtype=torch.float32).to(
        torch.bfloat16
    )
    image2_patches = torch.randn((8, 12), generator=generator, dtype=torch.float32).to(
        torch.bfloat16
    )
    video_patches = torch.randn((8, 12), generator=generator, dtype=torch.float32).to(
        torch.bfloat16
    )
    image1 = _param("image", image1_patches, size=(4, 4))
    image2 = _param("image", image2_patches, size=(4, 8))
    video = _param("video", video_patches, size=(4, 4), frames=2)
    params = [video, image1, image2]

    packed = frontend.build_batched_input(params)
    assert packed["patches"].shape == (20, 12)
    assert packed["image_sizes"] == [(4, 4), (4, 8)]
    assert packed["video_specs"] == [((4, 4), 2, [], 0.0)]
    modality_major = frontend(**packed)

    image1_rows = _sequential_features(frontend, "image", image1_patches, (4, 4))
    image2_rows = _sequential_features(frontend, "image", image2_patches, (4, 8))
    video_rows = _sequential_features(frontend, "video", video_patches, (4, 4), frames=2)
    # Projector weights use 0.05 scale, so projected rows are ~4e-3; atol=1e-4 detects row swaps.
    torch.testing.assert_close(
        modality_major,
        torch.cat([image1_rows, image2_rows, video_rows], dim=0),
        rtol=1e-2,
        atol=1e-4,
    )

    group = EncoderGroup(("image", "video"), frontend, frontend.build_batched_input)
    prompt_order = encode_multimodal_by_groups((group,), params)
    image1_batched, image2_batched, video_batched = modality_major.split([1, 2, 2], dim=0)
    torch.testing.assert_close(
        prompt_order,
        torch.cat([video_batched, image1_batched, image2_batched], dim=0),
        rtol=0,
        atol=0,
    )

    video2_patches = torch.randn((4, 12), generator=generator, dtype=torch.float32).to(
        torch.bfloat16
    )
    video2_rows = _sequential_features(frontend, "video", video2_patches, (4, 4), frames=1)
    reversed_metadata = MultimodalItemMetadata(
        [("video", 1), ("image", 1), ("video", 0), ("image", 0)],
        encoder_token_lengths=[4, 8, 8, 4],
        output_embedding_lengths=[1, 2, 2, 1],
        input_partitions={
            "image": {
                "patches": MultimodalItemPartition.packed([4, 8]),
                "image_sizes": MultimodalItemPartition(),
            },
            "video": {
                "patches": MultimodalItemPartition.packed([8, 4]),
                "frame_sizes": MultimodalItemPartition(),
                "templates": MultimodalItemPartition(),
                "pruning_rate": MultimodalItemPartition.shared(),
            },
        },
    )
    reversed_request = MultimodalParams(
        multimodal_data={
            "image": {
                "patches": torch.cat([image1_patches, image2_patches], dim=0),
                "image_sizes": [(4, 4), (4, 8)],
            },
            "video": {
                "patches": torch.cat([video_patches, video2_patches], dim=0),
                "frame_sizes": [(4, 4), (4, 4)],
                "templates": [[], []],
                "pruning_rate": 0.0,
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: reversed_metadata,
        }
    )
    reversed_packed = frontend.build_batched_input([reversed_request])
    assert reversed_packed["image_sizes"] == [(4, 4), (4, 8)]
    assert reversed_packed["video_specs"] == [((4, 4), 2, [], 0.0), ((4, 4), 1, [], 0.0)]
    reversed_modality_major = frontend(**reversed_packed)
    # Projector weights use 0.05 scale, so projected rows are ~4e-3; atol=1e-4 detects row swaps.
    torch.testing.assert_close(
        reversed_modality_major,
        torch.cat([image1_rows, image2_rows, video_rows, video2_rows], dim=0),
        rtol=1e-2,
        atol=1e-4,
    )
    img1_b, img2_b, vid1_b, vid2_b = reversed_modality_major.split([1, 2, 2, 1], dim=0)
    torch.testing.assert_close(
        encode_multimodal_by_groups((group,), [reversed_request]),
        torch.cat([vid2_b, img2_b, vid1_b, img1_b], dim=0),
        rtol=0,
        atol=0,
    )


def test_pp2_non_first_rank_v2_composite_multimodal(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.multimodal import (
        ShortcutBf16Sm90ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.pyexecutor.engine.multimodal import _validate_multimodal_input
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            multi_processor_count=1, major=9, minor=0, name="NVIDIA H100 80GB HBM3"
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def _make_text() -> NemotronShortcutTextConfig:
        text = NemotronShortcutTextConfig(
            dtype=torch.bfloat16,
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=64,
            index_topk=16,
            index_head_dim=64,
            gdp_num_heads=4,
            gdp_num_groups=4,
            gdp_head_dim=32,
            gdp_key_head_dim=128,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            moe_shared_expert_intermediate_size=64,
            moe_latent_size=32,
            block_types=["shortcut_moe_attn", "shortcut_moe_gdp"],
            residual_in_fp32=True,
            moe_router_bias_space="logit",
            gdp_g_clamp_value=20.0,
        )
        text.media_config = {"vision_config": {}, "image_token_id": 1}
        return text

    pp1_mapping = Mapping(world_size=2, rank=1, tp_size=1, pp_size=2, moe_tp_size=1, moe_ep_size=1)
    pp1_enabled = ShortcutBf16Sm90ForConditionalGenerationV2(
        ModelConfig(
            pretrained_config=_make_text(),
            disable_mm_encoder=False,
            modeling_v2_target=ShortcutBf16Sm90ForConditionalGenerationV2,
            mapping=pp1_mapping,
        )
    )
    assert not pp1_enabled.mm_encoders
    assert pp1_enabled.mm_encoder_groups == ()
    assert pp1_enabled.text_embedding_layer is None
    assert pp1_enabled.embedding_dim == 64
    assert pp1_enabled.embedding_dtype == torch.bfloat16

    sample_image = _param("image", torch.full((4, 12), 1, dtype=torch.bfloat16))
    assert pp1_enabled.select_multimodal_params([sample_image], num_context_requests=1) == []

    # With disable_mm_encoder=False, pp_rank=1 admits declared modalities, rejects unsupported
    # modalities, and still checks prompt token bounds.
    pp1_enabled.validate_request(
        SimpleNamespace(
            py_prompt_token_bound=10,
            is_generation_only_request=False,
            py_multimodal_data={"image": {}, "video": {}},
        )
    )
    with pytest.raises(ValueError, match="No local multimodal encoder supports"):
        pp1_enabled.validate_request(
            SimpleNamespace(
                py_prompt_token_bound=10,
                is_generation_only_request=False,
                py_multimodal_data={"audio": {}},
            )
        )
    with pytest.raises(ValueError, match="Token ID out of range"):
        pp1_enabled.validate_request(
            SimpleNamespace(
                py_prompt_token_bound=128,
                is_generation_only_request=False,
                py_multimodal_data={"image": {}},
            )
        )
    # Stage 1 mirrors stage 0's per-item output-length check for declared modalities.
    pp1_enabled.validate_multimodal_request_data(sample_image.multimodal_data)
    pp1_enabled.validate_multimodal_request_data({"image": {}, "multimodal_embedding": object()})
    for kind in ("image", "video"):
        with pytest.raises(ValueError, match="per-item output lengths"):
            pp1_enabled.validate_multimodal_request_data({kind: {}})

    loaded = []
    monkeypatch.setattr(pp1_enabled.llm, "load_weights", loaded.append)
    pp1_enabled.load_weights(
        {
            "model.vision_tower.patch_conv.weight": object(),
            "model.multi_modal_projector.linear_1.weight": object(),
            "model.video_patch_conv.weight": object(),
            "model.language_model.layers.1.input_layernorm.weight": object(),
        }
    )
    assert len(loaded) == 1
    assert list(loaded[0]) == ["model.language_model.layers.1.input_layernorm.weight"]

    pp1_disabled = ShortcutBf16Sm90ForConditionalGenerationV2(
        ModelConfig(
            pretrained_config=_make_text(),
            disable_mm_encoder=True,
            modeling_v2_target=ShortcutBf16Sm90ForConditionalGenerationV2,
            mapping=pp1_mapping,
        )
    )
    assert not pp1_disabled.mm_encoders
    for kind in ("image", "video"):
        with pytest.raises(ValueError, match=f"no local multimodal encoder for {kind}"):
            _validate_multimodal_input(pp1_disabled, {kind: {}})
    with pytest.raises(ValueError, match="does not accept precomputed multimodal embeddings"):
        _validate_multimodal_input(pp1_disabled, {"multimodal_embedding": object()})
    pp1_disabled.validate_multimodal_request_data({"image": {}})


def test_batched_video_template_matches_sequential_items() -> None:
    frontend = _initialized_frontend()
    embedding = torch.nn.Embedding(8, 8, dtype=torch.bfloat16)
    frontend.set_text_embedding(embedding)
    generator = torch.Generator().manual_seed(13)
    image_patches = torch.randn((8, 12), generator=generator, dtype=torch.float32).to(
        torch.bfloat16
    )
    video_patches = torch.randn((8, 12), generator=generator, dtype=torch.float32).to(
        torch.bfloat16
    )
    video2_patches = torch.randn((4, 12), generator=generator, dtype=torch.float32).to(
        torch.bfloat16
    )
    template = [5, 6, 5, 7]
    rate = 0.5

    patches = torch.cat([image_patches, video_patches, video2_patches], dim=0)
    batched = frontend(
        patches,
        image_sizes=[(4, 8)],
        video_specs=[
            ((4, 4), 2, template, rate),
            ((4, 4), 1, [], 0.0),
        ],
    )
    video1_expected = _sequential_features(
        frontend,
        "video",
        video_patches,
        (4, 4),
        frames=2,
        template=template,
        rate=rate,
        embedding=embedding,
    )
    assert len(video1_expected) == 3
    expected = torch.cat(
        [
            _sequential_features(frontend, "image", image_patches, (4, 8)),
            video1_expected,
            _sequential_features(frontend, "video", video2_patches, (4, 4), frames=1),
        ],
        dim=0,
    )
    # Projector weights use 0.05 scale, so projected rows are ~4e-3; atol=1e-4 detects row swaps.
    torch.testing.assert_close(batched, expected, rtol=1e-2, atol=1e-4)


def test_encoder_mixin_metadata_and_backend_selection() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.vision import (
        VISION_CALL_MAX_PATCHES,
        ShortcutVisionFrontend,
    )

    assert ShortcutVisionFrontend.supported_encoder_attention_backends == frozenset()
    assert ShortcutVisionFrontend.max_call_tokens == VISION_CALL_MAX_PATCHES
    frontend = ShortcutVisionFrontend(_small_media_config())
    assert frontend.attn_metadata is None
    frontend.setup_attn_metadata(17)
    frontend.setup_attn_metadata(17, {"attention": 3})
    assert frontend.attn_metadata is None


def test_encode_tower_batched_chunks_at_frame_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.vision import _frame_calls

    frontend = _initialized_frontend()
    grid = [(1, 2, 2), (1, 2, 4), (3, 2, 2)]
    seq_lens = [4, 8, 4, 4, 4]
    assert _frame_calls(grid, 8) == [[(1, 2, 2)], [(1, 2, 4)], [(2, 2, 2)], [(1, 2, 2)]]

    generator = torch.Generator().manual_seed(17)
    patches = torch.randn((24, 12), generator=generator, dtype=torch.float32).to(torch.bfloat16)
    unchunked = frontend.encode_tower_batched(patches, grid, seq_lens)

    monkeypatch.setattr(frontend, "max_call_tokens", 8)
    chunked = frontend.encode_tower_batched(patches, grid, seq_lens)
    torch.testing.assert_close(chunked, unchunked, rtol=1e-2, atol=1e-2)

    oversized = torch.zeros((16, 12), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="exceeds max_call_tokens"):
        frontend.encode_tower_batched(oversized, [(1, 4, 4)], [16])


def test_vision_frontend_rejects_inconsistent_grid_and_video_geometry() -> None:
    frontend = _initialized_frontend()
    bad_grids = [
        ([(1, 2, 2), (1, 2, 4)], [8, 4], 12),
        ([(1, 2, 2), (1, 2, 4)], [4, 8], 10),
        ([], [], 0),
        ([(0, 2, 2)], [], 0),
        ([(1, 0, 2)], [0], 0),
        ([(1, 3, 2)], [6], 6),
        ([(1, 6, 2)], [12], 12),
    ]
    for grid, seq_lens, patch_count in bad_grids:
        patches = torch.zeros((patch_count, 12), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="Image patches and grid dimensions"):
            frontend.encode_tower_batched(patches, grid, seq_lens)

    bad_videos = [
        ((3, 4), torch.zeros((4, 12), dtype=torch.bfloat16)),
        ((0, 4), torch.zeros((4, 12), dtype=torch.bfloat16)),
        ((4, 4), torch.zeros((6, 12), dtype=torch.bfloat16)),
    ]
    for size, patches in bad_videos:
        with pytest.raises(ValueError, match="Video patches and frame dimensions"):
            frontend.build_batched_input([_param("video", patches, size=size)])


def test_small_tower_matches_independent_conv2d_and_axial_rope_reference() -> None:
    from torch.nn import functional as F

    frontend = _initialized_frontend()
    generator = torch.Generator().manual_seed(19)
    image = torch.randn((1, 3, 8, 8), generator=generator, dtype=torch.float32).to(torch.bfloat16)

    patch, merge = frontend.patch, frontend.merge_size
    h_patches, w_patches = 8 // patch, 8 // patch
    merge_patches = []
    for tile_r in range(h_patches // merge):
        for tile_c in range(w_patches // merge):
            for sub_r in range(merge):
                for sub_c in range(merge):
                    r = (tile_r * merge + sub_r) * patch
                    c = (tile_c * merge + sub_c) * patch
                    merge_patches.append(image[0, :, r : r + patch, c : c + patch].reshape(-1))
    patches = torch.stack(merge_patches, dim=0)

    def ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight

    conv_w = frontend.w["patch"].float().reshape(-1, 3, patch, patch)
    raster = F.conv2d(image.float(), conv_w, stride=patch).squeeze(0).permute(1, 2, 0)
    raster = ref_rms_norm(raster, frontend.w["ln_pre"].float())

    inv = 1.0 / (
        frontend.theta
        ** (torch.arange(0, frontend.head_dim, 2, dtype=torch.float32) / frontend.head_dim)
    )
    cos_rows, sin_rows = [], []
    for r in range(h_patches):
        for c in range(w_patches):
            angle = torch.cat([r * inv[0::2], c * inv[1::2]])
            cos_rows.append(torch.cat([angle.cos(), angle.cos()]))
            sin_rows.append(torch.cat([angle.sin(), angle.sin()]))
    cos = torch.stack(cos_rows).unsqueeze(1)
    sin = torch.stack(sin_rows).unsqueeze(1)

    x = raster.reshape(h_patches * w_patches, -1)
    norm_x = ref_rms_norm(x, frontend.w["l0_attn_norm"].float())
    q, k, v = F.linear(norm_x, frontend.w["l0_qkv"].float()).chunk(3, dim=-1)
    q = q.view(-1, frontend.num_heads, frontend.head_dim)
    k = k.view(-1, frontend.num_heads, frontend.head_dim)
    v = v.view(-1, frontend.num_heads, frontend.head_dim)
    half = frontend.head_dim // 2
    q = q * cos + torch.cat([-q[..., half:], q[..., :half]], dim=-1) * sin
    k = k * cos + torch.cat([-k[..., half:], k[..., :half]], dim=-1) * sin
    attn = F.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        is_causal=False,
    )
    attn = attn.squeeze(0).transpose(0, 1).reshape(len(x), -1)
    x = x + F.linear(attn, frontend.w["l0_o"].float())
    norm_ffn = ref_rms_norm(x, frontend.w["l0_ffn_norm"].float())
    gate, up = F.linear(norm_ffn, frontend.w["l0_gate_up"].float()).chunk(2, dim=-1)
    x = x + F.linear(F.silu(gate) * up, frontend.w["l0_down"].float())

    expected = (
        x.reshape(h_patches // merge, merge, w_patches // merge, merge, -1)
        .permute(0, 2, 1, 3, 4)
        .reshape(h_patches * w_patches, -1)
    )
    actual = frontend.encode_tower_batched(
        patches, [(1, h_patches, w_patches)], [h_patches * w_patches]
    )
    # Reference runs in FP32 while the vision tower runs in BF16.
    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)


def _encoder_cache_test_model(*, max_bytes: int, disable_encoder: bool = False):
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.multimodal import (
        ShortcutBf16ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import EncoderGroup
    from tensorrt_llm.llmapi.llm_args import MultimodalConfig

    model = ShortcutBf16ForConditionalGenerationV2.__new__(ShortcutBf16ForConditionalGenerationV2)
    torch.nn.Module.__init__(model)
    frontend = _initialized_frontend()
    embedding = torch.nn.Embedding(16, 8, dtype=torch.bfloat16)
    with torch.no_grad():
        embedding.weight.copy_(
            torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8).to(torch.bfloat16) / 256
        )
    frontend.set_text_embedding(embedding)
    model.llm = SimpleNamespace(model=SimpleNamespace(embed_tokens=embedding))
    model.mm_encoders = torch.nn.ModuleDict({"vision": frontend})
    model.mm_encoder_groups = (
        EncoderGroup(("image", "video"), frontend, frontend.build_batched_input),
    )
    model.model_config = SimpleNamespace(
        multimodal_config=MultimodalConfig(encoder_cache_max_bytes=max_bytes),
        disable_mm_encoder=disable_encoder,
        torch_dtype=torch.bfloat16,
        extra_attrs={},
    )
    model._image_token_ids = torch.tensor([1], dtype=torch.int)
    return model


def _processed_media_param(process, prompt: str, media: dict) -> tuple[list[int], MultimodalParams]:
    from tensorrt_llm.inputs.multimodal import MultimodalRuntimeData

    ids, extra = process(
        {"prompt": prompt, "multi_modal_data": media},
        SamplingParams(),
    )
    multimodal_data = extra["multimodal_data"]
    runtime = MultimodalRuntimeData(
        past_seen_token_num=0,
        chunk_end_pos=len(ids),
        embed_mask_cumsum=multimodal_data["multimodal_embed_mask_cumsum"],
    )
    return ids, MultimodalParams(
        multimodal_input=extra["multimodal_input"],
        multimodal_data=multimodal_data,
        multimodal_runtime=runtime,
    )


def _prepare_media(model, ids: list[int], param: MultimodalParams) -> torch.Tensor:
    prepared = model.prepare_multimodal_inputs(
        input_ids=torch.tensor(ids),
        positions=None,
        multimodal_params=[param],
        num_context_requests=1,
    )
    assert prepared.input_ids is None
    assert prepared.inputs_embeds is not None
    return prepared.inputs_embeds


def _count_encoder_items(model) -> list[list[int]]:
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import EncoderGroup

    frontend = model.mm_encoders["vision"]
    original = frontend.build_batched_input
    calls = []

    def build(params):
        calls.append([len(param.item_metadata.item_refs) for param in params])
        return original(params)

    model.mm_encoder_groups = (EncoderGroup(("image", "video"), frontend, build),)
    return calls


def test_encoder_cache_declarations_and_activation() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.multimodal import (
        ShortcutBf16ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.multimodal import (
        ShortcutMultimodalModel,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.multimodal import (
        ShortcutNvfp4ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.vision import (
        ShortcutVisionFrontend,
    )

    assert ShortcutVisionFrontend.supports_encoder_cache is True
    assert ShortcutMultimodalModel.supports_encoder_cache is True
    assert ShortcutBf16ForConditionalGenerationV2.supports_encoder_cache is True
    assert ShortcutNvfp4ForConditionalGenerationV2.supports_encoder_cache is True

    assert _encoder_cache_test_model(max_bytes=16).encoder_cache_active is True
    assert _encoder_cache_test_model(max_bytes=0).encoder_cache_active is False
    assert (
        _encoder_cache_test_model(max_bytes=16, disable_encoder=True).encoder_cache_active is False
    )


@pytest.mark.parametrize("vision_gpu_normalize", [False, True])
def test_encoder_cache_real_hash_full_and_partial_image_hits(
    tmp_path: Path, vision_gpu_normalize: bool
) -> None:
    processor = _make_processor(tmp_path, vision_gpu_normalize=vision_gpu_normalize)
    process = create_input_processor_with_hash(processor, encoder_cache_enabled=True)
    model = _encoder_cache_test_model(max_bytes=4096)
    cache = model._initialize_multimodal_encoder_cache(4096)
    calls = _count_encoder_items(model)
    image_a = Image.new("RGB", (4, 4), (0, 0, 0))
    image_b = Image.new("RGB", (4, 4), (96, 96, 96))
    image_c = Image.new("RGB", (4, 4), (192, 192, 192))
    prompt = "<nemo:img><nemo:img>"

    ids, first_param = _processed_media_param(process, prompt, {"image": [image_a, image_b]})
    if vision_gpu_normalize:
        assert first_param.multimodal_data["image"]["patches"].dtype == torch.uint8
        assert "vision_normalization" in first_param.multimodal_data["image"]
    first = _prepare_media(model, ids, first_param)
    assert calls == [[2]]

    repeat_ids, repeat_param = _processed_media_param(
        process, prompt, {"image": [image_b, image_a]}
    )
    assert repeat_ids == ids
    repeat = _prepare_media(model, repeat_ids, repeat_param)
    assert calls == [[2]]
    assert cache.stats().hits == 2
    positions = (torch.tensor(ids) == 1).nonzero().flatten()
    expected_repeat = first.clone()
    expected_repeat[positions] = first[positions.flip(0)]
    assert torch.equal(repeat, expected_repeat)

    partial_ids, partial_param = _processed_media_param(
        process, prompt, {"image": [image_a, image_c]}
    )
    partial = _prepare_media(model, partial_ids, partial_param)
    assert calls == [[2], [1]]
    assert cache.stats().hits == 3

    reference = _encoder_cache_test_model(max_bytes=0)
    reference_ids, reference_param = _processed_media_param(
        process, prompt, {"image": [image_a, image_c]}
    )
    assert reference_ids == partial_ids
    uncached = _prepare_media(reference, reference_ids, reference_param)
    assert torch.equal(partial, uncached)


def test_encoder_cache_lru_eviction_reencodes_real_image(tmp_path: Path) -> None:
    processor = _make_processor(tmp_path)
    process = create_input_processor_with_hash(processor, encoder_cache_enabled=True)
    row_bytes = 8 * torch.bfloat16.itemsize
    model = _encoder_cache_test_model(max_bytes=row_bytes)
    cache = model._initialize_multimodal_encoder_cache(row_bytes)
    calls = _count_encoder_items(model)
    prompt = "<nemo:img>"
    image_a = Image.new("RGB", (4, 4), (0, 0, 0))
    image_b = Image.new("RGB", (4, 4), (255, 255, 255))

    outputs = []
    for image in (image_a, image_b, image_a):
        ids, param = _processed_media_param(process, prompt, {"image": image})
        assert param.item_metadata.output_embedding_lengths == (1,)
        outputs.append(_prepare_media(model, ids, param))

    assert calls == [[1], [1], [1]]
    stats = cache.stats()
    assert stats.hits == 0 and stats.misses == 3
    assert stats.evictions == 2 and stats.item_count == 1
    assert torch.equal(outputs[2], outputs[0])


def test_encoder_cache_real_hash_video_hit_and_fps_miss(tmp_path: Path) -> None:
    processor = _make_processor(tmp_path)
    processor._supports_video = True
    processor.video_pruning_rate = 0.5

    class VideoPromptProcessor:
        def get_video_prompt(
            self, timestamps, temporal_patch_size: int, frame_size: tuple[int, int]
        ) -> str:
            assert temporal_patch_size == 1
            block = processor._image_block(*frame_size)
            pieces = [block]
            for timestamp in timestamps[1:]:
                pieces.append("<row>" * (int(round(timestamp * 10)) + 1))
                pieces.append(block)
            return "".join(pieces)

    processor._video_prompt_processor = VideoPromptProcessor()
    process = create_input_processor_with_hash(processor, encoder_cache_enabled=True)
    model = _encoder_cache_test_model(max_bytes=4096)
    cache = model._initialize_multimodal_encoder_cache(4096)
    calls = _count_encoder_items(model)

    def video(fps: float, *, copy_frames: bool = False) -> VideoData:
        frames = [
            Image.new("RGB", (4, 4), (32 * i, 8, 4)) if copy_frames else frame
            for i, frame in enumerate(
                [Image.new("RGB", (4, 4), (0, 8, 4)), Image.new("RGB", (4, 4), (32, 8, 4))]
            )
        ]
        return VideoData(
            frames=frames,
            metadata={
                "fps": fps,
                "frames_indices": [0, 1],
                "total_num_frames": 2,
                "duration": 1.0,
            },
        )

    ids, first_param = _processed_media_param(process, "<nemo:video>", {"video": [video(2.0)]})
    first = _prepare_media(model, ids, first_param)
    assert calls == [[1]]
    assert cache.stats().misses == 1

    repeat_ids, repeat_param = _processed_media_param(
        process, "<nemo:video>", {"video": [video(2.0, copy_frames=True)]}
    )
    assert repeat_ids == ids
    repeat = _prepare_media(model, repeat_ids, repeat_param)
    assert calls == [[1]]
    assert cache.stats().hits == 1
    assert torch.equal(repeat, first)

    fps_ids, fps_param = _processed_media_param(
        process, "<nemo:video>", {"video": [video(4.0, copy_frames=True)]}
    )
    assert fps_ids != ids
    assert (
        fps_param.multimodal_input.multimodal_hashes
        != first_param.multimodal_input.multimodal_hashes
    )
    _prepare_media(model, fps_ids, fps_param)
    assert calls == [[1], [1]]
    stats = cache.stats()
    assert stats.hits == 1 and stats.misses == 2


def test_encoder_cache_real_hash_non_evs_video_metadata_and_partial_hit(tmp_path: Path) -> None:
    processor = _make_processor(tmp_path)
    _enable_video(processor)
    assert processor.video_pruning_rate == 0.0
    process = create_input_processor_with_hash(processor, encoder_cache_enabled=True)
    model = _encoder_cache_test_model(max_bytes=4096)
    cache = model._initialize_multimodal_encoder_cache(4096)
    calls = _count_encoder_items(model)

    def video(fps: float, frames_indices: list[int], *, color_offset: int = 0) -> VideoData:
        frames = [Image.new("RGB", (4, 4), (color_offset + 32 * i, 8, 4)) for i in range(2)]
        return VideoData(
            frames=frames,
            metadata={
                "fps": fps,
                "frames_indices": frames_indices,
                "total_num_frames": 4,
                "duration": 1.0,
            },
        )

    ids, first_param = _processed_media_param(
        process, "<nemo:video>", {"video": [video(2.0, [0, 1])]}
    )
    first = _prepare_media(model, ids, first_param)
    assert calls == [[1]]
    assert cache.stats().misses == 1

    repeat_ids, repeat_param = _processed_media_param(
        process, "<nemo:video>", {"video": [video(2.0, [0, 1])]}
    )
    assert repeat_ids == ids
    repeat = _prepare_media(model, repeat_ids, repeat_param)
    assert calls == [[1]]
    assert cache.stats().hits == 1
    assert torch.equal(repeat, first)

    for variant in (video(4.0, [0, 1]), video(2.0, [0, 2])):
        variant_ids, variant_param = _processed_media_param(
            process, "<nemo:video>", {"video": [variant]}
        )
        assert variant_ids == ids
        assert (
            variant_param.item_metadata.output_embedding_lengths
            == first_param.item_metadata.output_embedding_lengths
        )
        assert (
            variant_param.multimodal_input.multimodal_hashes
            != first_param.multimodal_input.multimodal_hashes
        )
        _prepare_media(model, variant_ids, variant_param)

    assert calls == [[1], [1], [1]]
    assert cache.stats().hits == 1 and cache.stats().misses == 3

    partial_media = {"video": [video(2.0, [0, 1]), video(2.0, [0, 1], color_offset=64)]}
    partial_ids, partial_param = _processed_media_param(
        process, "<nemo:video><nemo:video>", partial_media
    )
    partial = _prepare_media(model, partial_ids, partial_param)
    assert calls == [[1], [1], [1], [1]]
    assert cache.stats().hits == 2 and cache.stats().misses == 4

    reference = _encoder_cache_test_model(max_bytes=0)
    ref_ids, ref_param = _processed_media_param(process, "<nemo:video><nemo:video>", partial_media)
    assert ref_ids == partial_ids
    assert torch.equal(partial, _prepare_media(reference, ref_ids, ref_param))


def test_encoder_cache_with_encoder_dp_partial_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processor = _make_processor(tmp_path)
    process = create_input_processor_with_hash(processor, encoder_cache_enabled=True)

    embed_weight = (
        torch.arange(128 * 64, dtype=torch.float32).reshape(128, 64).to(torch.bfloat16) / 256
    )

    def init_weights(model) -> None:
        _initialize_shared_vision_weights(model)
        with torch.no_grad():
            model.llm.model.w["embed"].copy_(embed_weight)

    models = [_make_encoder_dp_model(rank, monkeypatch) for rank in (0, 1)]
    caches = []
    calls = []
    for model in models:
        init_weights(model)
        caches.append(model._initialize_multimodal_encoder_cache(65536))
        calls.append(_count_encoder_items(model))

    reference = _make_encoder_dp_model(
        0, monkeypatch, encoder_dp_size=None, encoder_cache_max_bytes=0
    )
    init_weights(reference)

    image_a = Image.new("RGB", (4, 4), (0, 0, 0))
    image_b = Image.new("RGB", (8, 4), (96, 96, 96))
    image_c = Image.new("RGB", (4, 4), (192, 192, 192))

    _, param_a = _processed_media_param(process, "<nemo:img>", {"image": [image_a]})
    _, param_b = _processed_media_param(process, "<nemo:img>", {"image": [image_b]})
    _, param_c = _processed_media_param(process, "<nemo:img>", {"image": [image_c]})
    expected_a = reference.encode_multimodal_inputs([param_a])
    expected_b = reference.encode_multimodal_inputs([param_b])
    expected_c = reference.encode_multimodal_inputs([param_c])

    def run_dp_step(
        prompt: str,
        images: list[Image.Image],
        expected_row_counts: list[int],
        expected_local: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        gathered = torch.cat(expected_local)
        outputs = []
        for rank, model in enumerate(models):
            ids, param = _processed_media_param(process, prompt, {"image": images})

            def exchange(values, rank=rank):
                rows = [[0] * len(values) for _ in range(2)]
                rows[rank] = list(values)
                return rows

            def allgather(tensor, row_counts, rank=rank):
                assert row_counts == expected_row_counts
                torch.testing.assert_close(tensor, expected_local[rank], rtol=0, atol=0)
                return gathered

            monkeypatch.setattr(model, "_exchange_encoder_status", exchange)
            monkeypatch.setattr(model, "_allgather_encoder_dp_output", allgather)
            outputs.append(_prepare_media(model, ids, param))
        return outputs

    empty = torch.empty((0, 64), dtype=torch.bfloat16)
    warm_outputs = run_dp_step("<nemo:img>", [image_a], [1, 0], [expected_a, empty])
    assert calls == [[[1]], []]
    assert all(cache.stats().item_count == 1 for cache in caches)
    assert torch.equal(warm_outputs[0], warm_outputs[1])

    partial_images = [image_a, image_b, image_c]
    partial_outputs = run_dp_step(
        "<nemo:img><nemo:img><nemo:img>",
        partial_images,
        [2, 1],
        [expected_b, expected_c],
    )
    assert calls == [[[1], [1]], [[1]]]
    assert all(
        cache.stats().hits == 1 and cache.stats().misses == 3 and cache.stats().item_count == 3
        for cache in caches
    )

    ref_ids, ref_param = _processed_media_param(
        process, "<nemo:img><nemo:img><nemo:img>", {"image": partial_images}
    )
    uncached = _prepare_media(reference, ref_ids, ref_param)
    for output in partial_outputs:
        assert torch.equal(output, uncached)

    for rank, model in enumerate(models):
        rev_ids, rev_param = _processed_media_param(
            process, "<nemo:img><nemo:img><nemo:img>", {"image": [image_c, image_b, image_a]}
        )

        def fail_allgather(*_args, **_kwargs):
            raise AssertionError("All items should hit the encoder cache on every rank.")

        monkeypatch.setattr(model, "_allgather_encoder_dp_output", fail_allgather)
        rev_out = _prepare_media(model, rev_ids, rev_param)
        if rank == 0:
            rev_rank0 = rev_out
        else:
            assert torch.equal(rev_out, rev_rank0)

    rev_ref_ids, rev_ref_param = _processed_media_param(
        process, "<nemo:img><nemo:img><nemo:img>", {"image": [image_c, image_b, image_a]}
    )
    assert torch.equal(rev_rank0, _prepare_media(reference, rev_ref_ids, rev_ref_param))

    assert calls == [[[1], [1]], [[1]]]
    assert all(cache.stats().hits == 4 and cache.stats().misses == 3 for cache in caches)


def _small_frontend_weights(frontend: ShortcutVisionFrontend) -> dict[str, torch.Tensor]:
    h, il, p, m = (
        frontend.num_heads * frontend.head_dim,
        frontend.intermediate_size,
        frontend.patch,
        frontend.merge_size,
    )
    tw = frontend.w["proj_1"].shape[0]
    gen = torch.Generator().manual_seed(23)

    def rand(*s: int) -> torch.Tensor:
        return (torch.randn(s, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    def norm(n: int) -> torch.Tensor:
        return (torch.ones(n, dtype=torch.float32) + rand(n).float()).to(torch.bfloat16)

    weights = {
        _VISION_PREFIX + "patch_conv.weight": rand(h, 3, p, p),
        _VISION_PREFIX + "ln_pre.weight": norm(h),
        _PROJECTOR_PREFIX + "norm.weight": norm(h),
        _PROJECTOR_PREFIX + "patch_merger.merging_layer.weight": rand(h, h * m * m),
        _PROJECTOR_PREFIX + "linear_1.weight": rand(tw, h),
        _PROJECTOR_PREFIX + "linear_2.weight": rand(tw, tw),
    }
    if frontend.has_video_patch_conv:
        weights[_VIDEO_PATCH_PREFIX + "weight"] = rand(
            h, 3 * frontend.video_temporal_patch_size, p, p
        )
    pref = f"{_VISION_PREFIX}transformer.layers.0."
    weights.update(
        {
            pref + "attention_norm.weight": norm(h),
            pref + "ffn_norm.weight": norm(h),
            pref + "attention.q_proj.weight": rand(h, h),
            pref + "attention.k_proj.weight": rand(h, h),
            pref + "attention.v_proj.weight": rand(h, h),
            pref + "attention.o_proj.weight": rand(h, h),
            pref + "feed_forward.gate_proj.weight": rand(il, h),
            pref + "feed_forward.up_proj.weight": rand(il, h),
            pref + "feed_forward.down_proj.weight": rand(h, il),
        }
    )
    return weights


def _small_video_frontend(temporal_patch_size: int = 2) -> ShortcutVisionFrontend:
    cfg = _small_media_config()
    cfg.video_temporal_patch_size = temporal_patch_size
    cfg.separate_video_embedder = True
    return ShortcutVisionFrontend(cfg)


@pytest.mark.parametrize(
    ("temporal_patch_size", "mode", "match"),
    [
        pytest.param(
            2,
            "missing",
            r"Vision weight mismatch.*model\.video_patch_conv\.weight",
            id="missing_video_patch_conv_for_t2",
        ),
        pytest.param(
            1,
            "unexpected",
            r"Vision weight mismatch.*model\.video_patch_conv\.weight",
            id="unexpected_video_patch_conv_for_t1",
        ),
        pytest.param(
            2,
            "conv3d_shape",
            r"model\.video_patch_conv\.weight: expected",
            id="conv3d_5d_video_patch_conv_for_t2",
        ),
    ],
)
def test_video_patch_conv_weight_mismatch(temporal_patch_size: int, mode: str, match: str) -> None:
    frontend = _small_video_frontend(temporal_patch_size)
    weights = _small_frontend_weights(_small_video_frontend(2))
    key = _VIDEO_PATCH_PREFIX + "weight"
    if mode == "missing":
        weights.pop(key)
    elif mode == "conv3d_shape":
        h, _, p, _ = weights[key].shape
        weights[key] = weights[key].reshape(h, 3, 2, p, p)
    with pytest.raises(ValueError, match=match):
        frontend.load_weights(weights)


def test_video_patch_conv_matches_conv2d_and_mixed_batching() -> None:
    frontend = _small_video_frontend(2)
    weights = _small_frontend_weights(frontend)
    frontend.load_weights(weights)
    frontend.post_load_weights()

    # Flattened video_patch_conv matches Conv2d on a 2-frame (6-channel) tubelet.
    gen = torch.Generator().manual_seed(29)
    p, m = frontend.patch, frontend.merge_size
    frames = torch.randn((2, 3, 8, 8), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    video_rows = (
        frames.reshape(2, 3, 8 // (p * m), m, p, 8 // (p * m), m, p)
        .permute(2, 5, 3, 6, 0, 1, 4, 7)
        .reshape(-1, 6 * p * p)
    )
    conv_out = (
        F.conv2d(
            frames.reshape(1, 6, 8, 8).float(),
            weights[_VIDEO_PATCH_PREFIX + "weight"].float(),
            stride=p,
        )
        .squeeze(0)
        .permute(1, 2, 0)
        .reshape(2, m, 2, m, -1)
        .permute(0, 2, 1, 3, 4)
        .reshape(-1, 8)
    )
    torch.testing.assert_close(
        frontend._embed_slice(None, video_rows, 0, len(video_rows)).float(),
        conv_out,
        rtol=2e-2,
        atol=2e-2,
    )

    # Mixed image + T=2 video batch with EVS and chunking straddling the modality boundary.
    embedding = torch.nn.Embedding(8, 8, dtype=torch.bfloat16)
    frontend.set_text_embedding(embedding)
    img_patches = torch.randn((4, 12), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    vid1_patches = torch.randn((4, 24), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    vid2_patches = torch.randn((8, 24), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    template, rate = [5, 6, 5, 7], 0.5
    params = [
        _param("video", vid1_patches, size=(4, 4), frames=1),
        _param(
            "video",
            vid2_patches,
            size=(4, 4),
            frames=2,
            template=template,
            rate=rate,
            output_length=3,
        ),
        _param("image", img_patches, size=(4, 4)),
    ]
    group = EncoderGroup(("image", "video"), frontend, frontend.build_batched_input)
    grouped = encode_multimodal_by_groups([group], params)
    # Call 0 [0, 8) straddles image_rows=4; call 1 [8, 16) exercises vid_start=4 > 0.
    frontend.max_call_tokens = 8
    chunked = encode_multimodal_by_groups([group], params)
    # Projector weights use 0.05 scale, so projected rows are ~4e-3; atol=1e-4 detects offset bugs.
    torch.testing.assert_close(chunked, grouped, rtol=1e-2, atol=1e-4)

    img_solo = frontend(patches=img_patches, image_sizes=[(4, 4)])
    vid1_solo = frontend(video_patches=vid1_patches, video_specs=[((4, 4), 1, [], 0.0)])
    vid2_raw = frontend(video_patches=vid2_patches, video_specs=[((4, 4), 2, [], 0.0)])
    vid2_evs = fuse_video_template(vid2_raw, (2, 2, 2), m, rate, template, embedding.forward)
    torch.testing.assert_close(
        grouped, torch.cat([vid1_solo, vid2_evs, img_solo], dim=0), rtol=1e-2, atol=1e-4
    )

    # T>1 rejects wrong video patch width in both build_batched_input and forward.
    with pytest.raises(ValueError, match="Video patches and frame dimensions are inconsistent"):
        frontend.build_batched_input([_param("video", img_patches, size=(4, 4), frames=1)])
    with pytest.raises(ValueError, match="Visual patches and grid dimensions are inconsistent"):
        frontend(video_patches=img_patches, video_specs=[((4, 4), 1, [], 0.0)])


class _LocalVideoInputProcessor(ShortcutInputProcessor):
    """ShortcutInputProcessor with a local video prompt formatter for offline unit tests."""

    @property
    def _video_prompt_processor(self) -> "_LocalVideoInputProcessor":
        return self

    def get_video_prompt(
        self,
        timestamps: Sequence[float],
        *,
        temporal_patch_size: int,
        frame_size: tuple[int, int],
    ) -> str:
        h, w = (edge // self.unit for edge in frame_size)
        row = self.image_token * w
        block = (row + self.image_break) * (h - 1) + row + self.image_end
        count = (len(timestamps) + temporal_patch_size - 1) // temporal_patch_size
        return " ".join([block] * count)


def test_temporal_video_input_processor_and_evs(processor: ShortcutInputProcessor) -> None:
    path = Path(processor.model_path)
    spec = json.loads((path / "processor_config.json").read_text())
    spec["video_temporal_patch_size"] = 2
    spec["image_processor"]["image_mean"] = [0.2, 0.5, 0.8]
    spec["image_processor"]["image_std"] = [0.25, 0.5, 0.75]
    (path / "processor_config.json").write_text(json.dumps(spec))

    cfg = NemotronShortcutConfig(
        dtype="bfloat16",
        image_token_id=1,
        video_temporal_patch_size=2,
        separate_video_embedder=True,
    )
    unpruned = _LocalVideoInputProcessor(str(path), cfg, processor.tokenizer)
    pruned = _LocalVideoInputProcessor(str(path), cfg, processor.tokenizer, video_pruning_rate=0.5)
    # Text-only disable_mm_encoder deployments still construct the processor without vision checks.
    no_separate_cfg = NemotronShortcutConfig(
        dtype="bfloat16",
        image_token_id=1,
        video_temporal_patch_size=2,
        separate_video_embedder=False,
    )
    assert (
        ShortcutInputProcessor(
            str(path), no_separate_cfg, processor.tokenizer
        ).video_temporal_patch_size
        == 2
    )

    assert unpruned.supported_modalities == frozenset(("image", "video"))
    assert unpruned.get_mm_max_tokens_per_item()["video"] == 32 * 16

    # 3 frames at T=2 pad the last frame to 2 tubelets -> [8, 24] patches.
    frames = [Image.new("RGB", (4, 4), c) for c in ((0, 0, 0), (255, 0, 0), (0, 255, 0))]
    ids_u, extra_u = unpruned(
        {
            "prompt": "<nemo:video>",
            "multi_modal_data": {"video": VideoData(frames=frames, metadata={"fps": 2.0})},
        },
        SamplingParams(add_special_tokens=False),
    )
    vid_u = extra_u["multimodal_data"]["video"]
    assert vid_u["patches"].shape == (8, 24) and ids_u.count(1) == 2
    f0, _ = unpruned.preprocess_image(frames[0])
    f1, _ = unpruned.preprocess_image(frames[1])
    f2, _ = unpruned.preprocess_image(frames[2])
    torch.testing.assert_close(vid_u["patches"][:4], torch.cat([f0, f1], dim=-1))
    torch.testing.assert_close(vid_u["patches"][4:], torch.cat([f2, f2], dim=-1))

    # GPU normalization path preserves per-channel T=2 tubelet patch values and rejects raw uint8.
    gpu_unpruned = _LocalVideoInputProcessor(
        str(path), cfg, processor.tokenizer, vision_gpu_normalize=True
    )
    _, extra_g = gpu_unpruned(
        {
            "prompt": "<nemo:video>",
            "multi_modal_data": {"video": VideoData(frames=frames, metadata={"fps": 2.0})},
        },
        SamplingParams(add_special_tokens=False),
    )
    raw_vid = extra_g["multimodal_data"]["video"]["patches"]
    assert raw_vid.dtype == torch.uint8
    frontend = _small_video_frontend(2)
    with pytest.raises(ValueError, match="normalized to bfloat16"):
        frontend(video_patches=raw_vid, video_specs=[((4, 4), 2, [], 0.0)])
    batched_g = frontend.build_batched_input(
        [MultimodalParams(multimodal_data=extra_g["multimodal_data"])]
    )
    torch.testing.assert_close(batched_g["video_patches"], vid_u["patches"])

    # EVS (rate=0.5) on 4 frames (2 tubelets of 2x2 merged patches) cuts visual tokens in half.
    big_frames = [Image.new("RGB", (8, 8), (i * 50, 0, 255 - i * 50)) for i in range(4)]
    ids_p, extra_p = pruned(
        {
            "prompt": "<nemo:video>",
            "multi_modal_data": {"video": VideoData(frames=big_frames, metadata={"fps": 2.0})},
        },
        SamplingParams(add_special_tokens=False),
    )
    meta_p = extra_p["multimodal_data"][MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    unpruned_count = unpruned.get_num_tokens_per_video(
        video=big_frames, video_metadata={"fps": 2.0}
    )
    pruned_count = pruned.get_num_tokens_per_video(video=big_frames, video_metadata={"fps": 2.0})
    assert unpruned_count == 12
    assert pruned_count == 8
    assert ids_p.count(1) == meta_p.output_embedding_lengths[0] == pruned_count

    # EVS rejects a video prompt whose image-token count disagrees with ceil(frames / T).
    class _FloorVideoInputProcessor(_LocalVideoInputProcessor):
        def get_video_prompt(
            self,
            timestamps: Sequence[float],
            *,
            temporal_patch_size: int,
            frame_size: tuple[int, int],
        ) -> str:
            h, w = (edge // self.unit for edge in frame_size)
            row = self.image_token * w
            block = (row + self.image_break) * (h - 1) + row + self.image_end
            return " ".join([block] * (len(timestamps) // temporal_patch_size))

    floor_pruned = _FloorVideoInputProcessor(
        str(path), cfg, processor.tokenizer, video_pruning_rate=0.5
    )
    with pytest.raises(ValueError, match="image tokens"):
        floor_pruned(
            {
                "prompt": "<nemo:video>",
                "multi_modal_data": {"video": VideoData(frames=frames, metadata={"fps": 2.0})},
            },
            SamplingParams(add_special_tokens=False),
        )


@pytest.mark.parametrize(
    ("temporal", "count", "budget", "rate", "expected_shape", "enc_lens", "out_lens"),
    [
        pytest.param(2, 1, 32, 0.5, (32, 24), [32], [8], id="t2_evs_budget_limited"),
        pytest.param(
            3, 2, 1024, 0.0, (704, 36), [352, 352], [88, 88], id="t3_multi_video_frame_capped"
        ),
    ],
)
def test_temporal_video_dummy_mm_data(
    processor: ShortcutInputProcessor,
    temporal: int,
    count: int,
    budget: int,
    rate: float,
    expected_shape: tuple[int, int],
    enc_lens: list[int],
    out_lens: list[int],
) -> None:
    path = Path(processor.model_path)
    spec = json.loads((path / "processor_config.json").read_text())
    spec["video_temporal_patch_size"] = temporal
    (path / "processor_config.json").write_text(json.dumps(spec))
    cfg = NemotronShortcutConfig(
        dtype="bfloat16",
        image_token_id=1,
        video_temporal_patch_size=temporal,
        separate_video_embedder=True,
    )
    proc = _LocalVideoInputProcessor(str(path), cfg, processor.tokenizer, video_pruning_rate=rate)
    dummy = proc.get_dummy_mm_data(max_num_encoder_tokens=budget, mm_counts={"video": count})
    meta = dummy[MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert dummy["video"]["patches"].shape == expected_shape
    assert list(meta.encoder_token_lengths) == enc_lens
    assert list(meta.output_embedding_lengths) == out_lens


@pytest.mark.parametrize(
    ("spec_temporal", "model_temporal"),
    [
        pytest.param(2, 1, id="int_mismatch"),
        pytest.param(2.5, 2, id="float_truncation"),
        pytest.param(True, 1, id="bool_value"),
    ],
)
def test_temporal_video_processor_rejects_config_mismatch(
    processor: ShortcutInputProcessor, spec_temporal: Any, model_temporal: int
) -> None:
    path = Path(processor.model_path)
    spec = json.loads((path / "processor_config.json").read_text())
    spec["video_temporal_patch_size"] = spec_temporal
    (path / "processor_config.json").write_text(json.dumps(spec))
    mismatch_cfg = NemotronShortcutConfig(
        dtype="bfloat16",
        image_token_id=1,
        video_temporal_patch_size=model_temporal,
        separate_video_embedder=model_temporal > 1,
    )
    with pytest.raises(ValueError, match="must match model config"):
        ShortcutInputProcessor(str(path), mismatch_cfg, processor.tokenizer)
