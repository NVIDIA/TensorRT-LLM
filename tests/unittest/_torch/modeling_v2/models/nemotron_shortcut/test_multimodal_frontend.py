# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from tensorrt_llm._torch.configs.nemotron_shortcut import (
    NemotronShortcutConfig,
    NemotronShortcutTextConfig,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.input_processor import (
    ShortcutInputProcessor,
)
from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config
from tensorrt_llm.inputs.model_config import resolve_top_level_model_type
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalItemPartition,
    MultimodalParams,
)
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


@pytest.fixture
def processor(tmp_path: Path) -> ShortcutInputProcessor:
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
            "image_mean": [0, 0, 0],
            "image_std": [1, 1, 1],
        },
    }
    (tmp_path / "processor_config.json").write_text(json.dumps(spec))
    config = NemotronShortcutConfig(dtype="bfloat16", image_token_id=1)
    return ShortcutInputProcessor(str(tmp_path), config, TransformersTokenizer(tokenizer))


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


def test_patch_order_follows_learned_merge(processor: ShortcutInputProcessor) -> None:
    image = torch.arange(64, dtype=torch.float32).view(1, 8, 8) / 64
    patches, size = processor.preprocess_image(image)
    assert size == (8, 8)
    # Top-left pixels of the four patches in each tile, in raster tile order.
    expected = [0, 2, 16, 18, 4, 6, 20, 22, 32, 34, 48, 50, 36, 38, 52, 54]
    assert (patches[:, 0] * 64).tolist() == expected
    assert patches[0, :4].tolist() == [0, 1 / 64, 8 / 64, 9 / 64]


def test_video_frame_limit(processor: ShortcutInputProcessor) -> None:
    frames = [Image.new("RGB", (4, 4))] * 65
    with pytest.raises(ValueError, match="at most 64 frames"):
        processor.get_num_tokens_per_video(video=frames, video_metadata={"fps": 2})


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
    config = NemotronShortcutConfig(vision_config={}, dtype="bfloat16", image_token_id=1)
    config.save_pretrained(path)
    chat_config = load_pretrained_config(str(path))
    enabled = create_input_processor(str(path), processor.tokenizer)
    assert isinstance(enabled, ShortcutInputProcessor)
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
    assert model.text_embedding_layer(torch.tensor([1])).shape == (1, text.hidden_size)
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


def _param(modality: str, patches: torch.Tensor) -> MultimodalParams:
    size = (4, 4)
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
            "templates": [[]],
            "pruning_rate": 0.0,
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
        output_embedding_lengths=[1],
        input_partitions={modality: partitions},
    )
    return MultimodalParams(
        multimodal_data={modality: data, MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata}
    )


def test_grouped_encoding_restores_prompt_order(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.vision import (
        ShortcutVisionFrontend,
    )
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
        EncoderGroup,
        encode_multimodal_by_groups,
    )

    frontend = ShortcutVisionFrontend(_small_media_config())
    frontend.cache_derived_state()
    embedding = torch.nn.Embedding(8, 8)
    frontend.set_text_embedding(embedding)
    assert frontend._text_embedding == embedding.forward
    assert all(module is not embedding for module in frontend.modules())

    monkeypatch.setattr(
        frontend,
        "encode_tower",
        lambda patches, size: patches.float().mean(dim=1, keepdim=True),
    )
    monkeypatch.setattr(frontend, "project", lambda rows: rows.mean(dim=0, keepdim=True))
    video = _param("video", torch.full((4, 12), 7, dtype=torch.bfloat16))
    image = _param("image", torch.full((4, 12), 3, dtype=torch.bfloat16))

    packed = frontend.build_batched_input([video, image])
    assert len(packed["videos"]) == len(packed["images"]) == 1
    modality_major = frontend(**packed)
    assert modality_major.flatten().tolist() == [3.0, 7.0]

    group = EncoderGroup(("image", "video"), frontend, frontend.build_batched_input)
    prompt_order = encode_multimodal_by_groups((group,), [video, image])
    assert prompt_order.flatten().tolist() == [7.0, 3.0]

    size = (4, 4)
    image_patches = torch.cat(
        [torch.full((4, 12), value, dtype=torch.bfloat16) for value in (1, 2)]
    )
    video_patches = torch.cat(
        [torch.full((4, 12), value, dtype=torch.bfloat16) for value in (5, 9)]
    )
    metadata = MultimodalItemMetadata(
        [("video", 1), ("image", 1), ("video", 0), ("image", 0)],
        encoder_token_lengths=[4, 4, 4, 4],
        output_embedding_lengths=[1, 1, 1, 1],
        input_partitions={
            "image": {
                "patches": MultimodalItemPartition.packed([4, 4]),
                "image_sizes": MultimodalItemPartition(),
            },
            "video": {
                "patches": MultimodalItemPartition.packed([4, 4]),
                "frame_sizes": MultimodalItemPartition(),
                "templates": MultimodalItemPartition(),
                "pruning_rate": MultimodalItemPartition.shared(),
            },
        },
    )
    reversed_request = MultimodalParams(
        multimodal_data={
            "image": {"patches": image_patches, "image_sizes": [size, size]},
            "video": {
                "patches": video_patches,
                "frame_sizes": [size, size],
                "templates": [[], []],
                "pruning_rate": 0.0,
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata,
        }
    )
    modality_major = frontend(**frontend.build_batched_input([reversed_request]))
    assert modality_major.flatten().tolist() == [1.0, 2.0, 5.0, 9.0]
    prompt_order = encode_multimodal_by_groups((group,), [reversed_request])
    assert prompt_order.flatten().tolist() == [9.0, 2.0, 5.0, 1.0]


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
