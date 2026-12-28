# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from zipfile import ZipFile

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.executor import DiffusionRequest
from tensorrt_llm._torch.visual_gen.modeling_v2.models.longlive.bf16.pipeline import (
    LongLive2Pipeline,
    _decode_chunk,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.longlive.bf16.scheduler import (
    LongLiveScheduler,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.longlive.checkpoint import (
    CHECKPOINT_FILE,
    HF_ID,
    HF_REVISION,
    PIPELINE_NAME,
    load_denoiser_weights,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.longlive.denoiser import LongLiveDenoiser
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY, AutoPipeline
from tensorrt_llm.visual_gen.args import VisualGenArgs
from tensorrt_llm.visual_gen.params import MediaRef, VisualGenParams

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    ("local_vae", "enable"), [(False, None), (True, None), (False, False), (False, True)]
)
def test_native_checkpoint_routing(tmp_path, local_vae, enable):
    if local_vae:
        (tmp_path / "vae").mkdir()
        (tmp_path / "vae" / "config.json").write_text("{}")
    with ZipFile(tmp_path / CHECKPOINT_FILE, mode="w") as archive:
        archive.writestr("longlive2_merged_generator/data.pkl", b"")
    assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == PIPELINE_NAME
    options = {} if enable is None else {"enable": enable}
    args = VisualGenArgs(model=str(tmp_path), torch_compile_config=options)
    original_compile_config = args.torch_compile_config.model_dump()
    original_fields = args.torch_compile_config.model_fields_set.copy()
    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path), args=args)
    assert config.torch_compile.enable is bool(enable)
    assert args.torch_compile_config.model_dump() == original_compile_config
    assert args.torch_compile_config.model_fields_set == original_fields
    assert AutoPipeline.resolve_class(config, str(tmp_path)) is LongLive2Pipeline
    assert CHECKPOINT_FILE in PIPELINE_REGISTRY[PIPELINE_NAME].download_patterns


@pytest.mark.parametrize("revision", [None, "explicit-revision"])
def test_hub_checkpoint_revision(tmp_path, monkeypatch, revision):
    def download(model, *, allow_patterns, revision):
        assert model == HF_ID
        assert allow_patterns == [CHECKPOINT_FILE]
        assert revision == expected_revision
        return tmp_path

    expected_revision = revision or HF_REVISION
    monkeypatch.setattr(
        "tensorrt_llm._torch.visual_gen.pipeline_loader.download_hf_partial", download
    )
    loader = PipelineLoader(VisualGenArgs(model=HF_ID, revision=revision), device="cpu")
    assert loader._resolve_checkpoint_dir(HF_ID) == str(tmp_path)


@pytest.mark.parametrize(("frames", "advances"), [(1, 1), (29, 1), (30, 2), (61, 2), (62, 3)])
def test_session_length_includes_short_first_chunk(frames, advances):
    pipeline = object.__new__(LongLive2Pipeline)
    params = VisualGenParams(**{**pipeline.default_generation_params, "num_frames": frames})
    caps = pipeline.session_capabilities(DiffusionRequest(0, ["A robot"], params))
    assert caps.length == advances
    assert caps.stream("video").max_shape[1] == min(32, frames)


@pytest.fixture
def native_checkpoint():
    return {
        "generator": {"model.weight": torch.ones(1)},
        "checkpoint_format": "longlive_generator_merged_lora",
        "model_name": "Wan2.2-TI2V-5B",
        "dtype": "bfloat16",
    }


def test_checkpoint_load_is_strict(tmp_path, native_checkpoint):
    model = LongLiveDenoiser(dim=24, ffn_dim=32, heads=2, layers=1, text_dim=16, channels=2)
    native_checkpoint["generator"] = {
        f"model.{key}": value for key, value in model.state_dict().items()
    }
    torch.save(native_checkpoint, tmp_path / CHECKPOINT_FILE)
    model.load_state_dict(load_denoiser_weights(str(tmp_path)), strict=True)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_name", "different-model"),
        ("checkpoint_format", "unmerged"),
        ("dtype", "float16"),
        ("generator", {}),
        ("generator", {"model.weight": 1}),
        ("generator", {"weight": torch.ones(1)}),
        ("generator", {1: torch.ones(1)}),
    ],
)
def test_checkpoint_rejects_invalid_fields(tmp_path, native_checkpoint, field, value):
    torch.save({**native_checkpoint, field: value}, tmp_path / CHECKPOINT_FILE)
    with pytest.raises(ValueError, match="merged LongLive 2.0"):
        load_denoiser_weights(str(tmp_path))


@pytest.mark.parametrize(
    ("prompts", "overrides", "message"),
    [
        (["A robot"], {"num_frames": 510}, "supports at most"),
        (["A robot"], {"height": 736}, "pixels per frame"),
        ([], {}, "one non-empty prompt"),
        (["First", "Second"], {}, "one non-empty prompt"),
        ([" "], {}, "one non-empty prompt"),
        (["A robot"], {"num_images_per_prompt": 2}, "one video per request"),
        (["A robot"], {"guidance_scale": 2.0}, "requires guidance_scale=1.0"),
        (["A robot"], {"negative_prompt": "Blur"}, "empty negative prompt"),
        (["A robot"], {"num_inference_steps": 5}, "uses four denoising steps"),
        (["A robot"], {"max_sequence_length": 0}, "must be between 1 and 512"),
        (["A robot"], {"max_sequence_length": 513}, "must be between 1 and 512"),
        (
            ["A robot"],
            {"image_reference": MediaRef(content="example.png", format="path")},
            "supports text-to-video generation",
        ),
    ],
)
def test_request_rejects_unsupported_inputs(prompts, overrides, message):
    pipeline = object.__new__(LongLive2Pipeline)
    params = VisualGenParams(**{**pipeline.default_generation_params, **overrides})
    with pytest.raises(ValueError, match=message):
        pipeline.prepare_request(DiffusionRequest(0, prompts, params))


@pytest.mark.parametrize(
    "overrides",
    [
        {"attention_config": {"backend": "TRTLLM"}},
        {"cuda_graph_config": {"enable": True}},
        {"torch_compile_config": {"enable": True}},
    ],
)
def test_pipeline_rejects_unsupported_options(tmp_path, overrides):
    with ZipFile(tmp_path / CHECKPOINT_FILE, mode="w") as archive:
        archive.writestr("longlive2_merged_generator/data.pkl", b"")
    args = VisualGenArgs(model=str(tmp_path), **overrides)
    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path), args=args)
    with pytest.raises(ValueError, match="requires one GPU, eager BF16, and dense attention"):
        LongLive2Pipeline(config)


def test_load_rejects_incomplete_local_bundle(tmp_path):
    (tmp_path / "vae").mkdir()
    pipeline = object.__new__(LongLive2Pipeline)
    with pytest.raises(ValueError, match="missing Wan components: text_encoder, tokenizer"):
        pipeline.load_standard_components(str(tmp_path), torch.device("cpu"))


def test_chunk_cache_preserves_first_block_and_commits_clean_history():
    generator = torch.Generator().manual_seed(17)
    model = LongLiveDenoiser(dim=24, ffn_dim=32, heads=2, layers=1, text_dim=16, channels=2)
    prompt = torch.randn((1, 8, 16), generator=generator)
    chunks = torch.randn((5, 1, 2, 2, 4, 4), generator=generator)
    caches = model.new_cache(prompt)
    committed = []
    with torch.inference_mode():
        for index, chunk in enumerate(chunks):
            rope = model.rotary(chunk, index * chunk.shape[2])
            flow = model(chunk, torch.tensor(999), rope, caches)
            assert flow.shape == chunk.shape
            assert len(caches[0].history) == min(index, 3)
            model(chunk, torch.tensor(0), rope, caches, commit=True)
            committed.append(caches[0].history[-1])
    assert [id(kv) for kv in caches[0].history] == [id(committed[i]) for i in (0, 3, 4)]
    assert not model.new_cache(prompt)[0].history


def test_reference_timesteps_reset_for_each_chunk():
    scheduler = LongLiveScheduler()
    assert scheduler.timesteps.tolist() == [999, 937, 833, 624]
    latents = torch.ones(1, 2, 2, 4, 4)
    flow = torch.full_like(latents, 0.5)
    first_step = scheduler.step(flow, latents)
    next_chunk = LongLiveScheduler()
    torch.testing.assert_close(
        next_chunk.step(flow, latents),
        first_step,
        rtol=0,
        atol=0,
    )


def test_vae_chunk_boundary_matches_whole_decode():
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan

    vae = AutoencoderKLWan(
        base_dim=4,
        z_dim=2,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        patch_size=2,
        is_residual=True,
        in_channels=12,
        out_channels=12,
    ).eval()
    latents = torch.randn((1, 2, 3, 2, 2), generator=torch.Generator().manual_seed(42))
    history = [None] * sum(isinstance(layer, torch.nn.Conv3d) for layer in vae.decoder.modules())
    with torch.inference_mode():
        first = _decode_chunk(vae, latents[:, :, :2], history, first=True)
        second = _decode_chunk(vae, latents[:, :, 2:], history, first=False)
        expected = vae.decode(latents).sample
    assert (first.size(2), second.size(2)) == (5, 4)
    torch.testing.assert_close(torch.cat((first, second), dim=2).clamp(-1, 1), expected)
