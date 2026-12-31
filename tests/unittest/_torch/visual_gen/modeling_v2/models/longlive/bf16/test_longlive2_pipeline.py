# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call
from zipfile import ZipFile

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.executor import DiffusionRequest
from tensorrt_llm._torch.visual_gen.modeling_v2.models.longlive.bf16 import (
    pipeline as longlive_pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.longlive.bf16.pipeline import (
    LongLive2Pipeline,
    _decode_chunk,
    _GenerationState,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.longlive.bf16.scheduler import (
    LongLiveScheduler,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.longlive.checkpoint import (
    CHECKPOINT_FILE,
    WAN_COMPONENTS_ID,
    WAN_COMPONENTS_REVISION,
    load_denoiser_weights,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.longlive.denoiser import (
    LATENT_CHUNK_FRAMES,
    LayerCache,
    LongLiveDenoiser,
)
from tensorrt_llm._torch.visual_gen.output import PipelineOutput
from tensorrt_llm._torch.visual_gen.session_protocol import SessionOpened
from tensorrt_llm._torch.visual_gen.slot_pool import StreamBuffer
from tensorrt_llm.visual_gen.args import VisualGenArgs
from tensorrt_llm.visual_gen.params import MediaRef, VisualGenParams

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(("frames", "advances"), [(1, 1), (29, 1), (30, 2), (61, 2), (62, 3)])
def test_session_length_includes_short_first_chunk(frames: int, advances: int) -> None:
    pipeline = object.__new__(LongLive2Pipeline)
    params = VisualGenParams(**{**pipeline.default_generation_params, "num_frames": frames})
    caps = pipeline.session_capabilities(DiffusionRequest(0, ["A robot"], params))
    assert caps.length == advances
    assert caps.stream("video").max_shape[1] == min(32, frames)


def test_open_session_draws_seeded_noise_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = object.__new__(LongLive2Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._device = torch.device("meta")
    pipeline.pipeline_config = SimpleNamespace(torch_dtype=torch.bfloat16)
    pipeline.transformer = SimpleNamespace(new_cache=Mock(return_value=[]))
    pipeline._decoder_cache_size = 0
    monkeypatch.setattr(pipeline, "_encode_prompt", Mock())
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setenv("TLLM_VISUALGEN_CPU_RNG", "1")
    draw_noise = Mock(wraps=torch.randn)
    monkeypatch.setattr(torch, "randn", draw_noise)
    params = VisualGenParams(
        **{
            **pipeline.default_generation_params,
            "num_frames": 30,
            "width": 32,
            "height": 32,
            "seed": 17,
        }
    )
    request = DiffusionRequest(0, ["A robot"], params)

    state, _ = pipeline.open_session(request, None)

    assert draw_noise.call_count == 1
    args, kwargs = draw_noise.call_args
    assert args == ((1, 2 * LATENT_CHUNK_FRAMES, 48, 2, 2),)
    assert kwargs["device"] == torch.device("cpu")
    assert kwargs["generator"].initial_seed() == 17
    assert state.noise.device == torch.device("meta")
    assert state.noise.shape == (1, 48, 2 * LATENT_CHUNK_FRAMES, 2, 2)


def test_checkpoint_load_is_strict(tmp_path: Path) -> None:
    model = LongLiveDenoiser(dim=24, ffn_dim=32, heads=2, layers=1, text_dim=16, channels=2)
    native_checkpoint = {
        "generator": {f"model.{key}": value for key, value in model.state_dict().items()},
        "checkpoint_format": "longlive_generator_merged_lora",
        "model_name": "Wan2.2-TI2V-5B",
        "dtype": "bfloat16",
    }
    torch.save(native_checkpoint, tmp_path / CHECKPOINT_FILE)
    weights = load_denoiser_weights(str(tmp_path))
    pipeline = object.__new__(LongLive2Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = SimpleNamespace(torch_dtype=torch.bfloat16)
    pipeline.transformer = model
    pipeline.load_weights(weights)
    for name, param in model.state_dict().items():
        torch.testing.assert_close(param, weights[name].to(torch.bfloat16))

    missing = weights.copy()
    missing.pop("patch_embedding.weight")
    with pytest.raises(RuntimeError, match="Missing key"):
        pipeline.load_weights(missing)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        pipeline.load_weights({**weights, "unexpected": torch.zeros(1)})


@pytest.mark.parametrize(
    ("prompts", "overrides", "message"),
    [
        (["A robot"], {"num_frames": 510}, "supports at most"),
        (["A robot"], {"height": 736}, "pixels per frame"),
        (["A robot"], {"width": 257}, "must be multiples"),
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
def test_request_rejects_unsupported_inputs(
    prompts: list[str], overrides: dict, message: str
) -> None:
    pipeline = object.__new__(LongLive2Pipeline)
    params = VisualGenParams(**{**pipeline.default_generation_params, **overrides})
    with pytest.raises(ValueError, match=message) as error:
        pipeline.prepare_request(DiffusionRequest(0, prompts, params))
    reply = SessionOpened(
        session_id=0,
        error=str(error.value),
        error_type=pipeline.classify_request_failure(error.value),
    )
    assert type(reply.exception()) is ValueError
    assert pipeline.classify_request_failure(ValueError("Internal failure")) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"attention_config": {"backend": "TRTLLM"}},
        {"cuda_graph_config": {"enable": True}},
        {"torch_compile_config": {"enable": True}},
        {"parallel_config": {"ulysses_size": 2}},
        {"parallel_config": {"cfg_size": 2}},
    ],
)
def test_pipeline_rejects_unsupported_options(tmp_path: Path, overrides: dict) -> None:
    with ZipFile(tmp_path / CHECKPOINT_FILE, mode="w") as archive:
        archive.writestr("longlive2_merged_generator/data.pkl", b"")
    args = VisualGenArgs(model=str(tmp_path), **overrides)
    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path), args=args)
    with pytest.raises(ValueError, match=f"Unsupported settings: {next(iter(overrides))}"):
        LongLive2Pipeline(config)


def test_load_rejects_incomplete_local_bundle(tmp_path: Path) -> None:
    (tmp_path / "vae").mkdir()
    pipeline = object.__new__(LongLive2Pipeline)
    with pytest.raises(ValueError, match="missing Wan components: text_encoder, tokenizer"):
        pipeline.load_standard_components(str(tmp_path), torch.device("cpu"))


def test_load_components_falls_back_to_pinned_wan_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from diffusers import AutoencoderKLWan
    from transformers import AutoTokenizer, UMT5EncoderModel

    checkpoint_dir = tmp_path / "generator"
    checkpoint_dir.mkdir()
    snapshot = tmp_path / "wan"
    download = Mock(return_value=snapshot)
    monkeypatch.setattr(longlive_pipeline, "download_hf_partial", download)
    tokenizer_loader = Mock()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_loader)
    encoder_loader = Mock(return_value=torch.nn.Identity())
    monkeypatch.setattr(UMT5EncoderModel, "from_pretrained", encoder_loader)

    dtype = torch.bfloat16
    vae_loader = Mock()
    vae = vae_loader.return_value
    vae.eval.return_value = vae
    vae.requires_grad_.return_value = vae
    vae.to.return_value = vae
    vae.decoder = torch.nn.Identity()
    vae.dtype = dtype
    vae.config = SimpleNamespace(latents_mean=[0.0], latents_std=[1.0])
    monkeypatch.setattr(AutoencoderKLWan, "from_pretrained", vae_loader)

    pipeline = object.__new__(LongLive2Pipeline)
    torch.nn.Module.__init__(pipeline)
    monkeypatch.setattr(LongLive2Pipeline, "dtype", dtype)
    pipeline.load_standard_components(str(checkpoint_dir), torch.device("cpu"))

    download.assert_called_once_with(
        WAN_COMPONENTS_ID,
        allow_patterns=["text_encoder/*", "tokenizer/*", "vae/*"],
        revision=WAN_COMPONENTS_REVISION,
    )
    tokenizer_loader.assert_called_once_with(snapshot, subfolder="tokenizer")
    encoder_loader.assert_called_once_with(snapshot, subfolder="text_encoder", dtype=dtype)
    vae_loader.assert_called_once_with(snapshot, subfolder="vae", torch_dtype=dtype)


def test_encode_short_prompt_masks_and_pads_context(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers import BatchEncoding

    pipeline = object.__new__(LongLive2Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._device = torch.device("cpu")
    monkeypatch.setattr(LongLive2Pipeline, "dtype", torch.bfloat16)
    tokens = BatchEncoding(
        {"input_ids": torch.tensor([[3, 7, 0, 0]]), "attention_mask": torch.tensor([[1, 1, 0, 0]])}
    )
    hidden = torch.arange(1, 9, dtype=torch.float32).reshape(1, 4, 2)
    pipeline.tokenizer = Mock(return_value=tokens)
    pipeline.text_encoder = Mock(return_value=SimpleNamespace(last_hidden_state=hidden))

    context = pipeline._encode_prompt("A robot", max_length=4)

    pipeline.tokenizer.assert_called_once_with(
        "A robot", padding="max_length", max_length=4, truncation=True, return_tensors="pt"
    )
    pipeline.text_encoder.assert_called_once_with(**tokens)
    assert context.shape == (1, 512, 2)
    torch.testing.assert_close(context[:, :2], hidden[:, :2].to(torch.bfloat16))
    torch.testing.assert_close(context[:, 2:], torch.zeros_like(context[:, 2:]))


def test_scheduler_matches_upstream_bf16_samples() -> None:
    scheduler = LongLiveScheduler()
    assert scheduler.timesteps.tolist() == [999, 937, 833, 624]
    sample = torch.tensor([[1.375, -0.625, 0.25, -1.125]], dtype=torch.bfloat16)
    flows = [
        [0.625, -0.375, 0.375, -0.625],
        [1.0, -0.5, 0.25, -0.875],
        [0.375, 0.25, -0.125, 0.625],
        [-0.125, 0.5, -1.0, 0.875],
    ]
    # CPU outputs from FlowUniPCMultistepScheduler at NVlabs/LongLive commit 9fe46db.
    expected = [
        [1.3359375, -0.6015625, 0.2265625, -1.0859375],
        [1.2265625, -0.546875, 0.205078125, -0.98828125],
        [1.234375, -0.70703125, 0.28515625, -1.3359375],
        [1.3125, -1.015625, 0.91015625, -1.8828125],
    ]
    for flow, target in zip(flows, expected, strict=True):
        sample = scheduler.step(torch.tensor([flow], dtype=sample.dtype), sample)
        torch.testing.assert_close(
            sample, torch.tensor([target], dtype=torch.bfloat16), rtol=0, atol=0
        )


@pytest.mark.parametrize("frame_counts", [(29, 1), (29, 32, 1)])
def test_advance_trims_the_final_chunk(
    monkeypatch: pytest.MonkeyPatch, frame_counts: tuple[int, ...]
) -> None:
    pipeline = object.__new__(LongLive2Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._device = torch.device("cpu")
    pipeline.vae = SimpleNamespace(dtype=torch.float32)
    pipeline._latent_inv_std = torch.ones(1)
    pipeline._latent_mean = torch.zeros(1)
    monkeypatch.setattr(pipeline, "_profile_denoise_steps", enumerate)
    pipeline.transformer = Mock(
        side_effect=lambda latent, *_args, **_kwargs: torch.ones_like(latent)
    )

    def decode(
        vae: SimpleNamespace,
        latent: torch.Tensor,
        history: list[torch.Tensor | str | None],
        first: bool,
    ) -> torch.Tensor:
        return torch.zeros(1, 3, 29 if first else 32, 1, 1)

    decode_chunk = Mock(side_effect=decode)
    monkeypatch.setattr(longlive_pipeline, "_decode_chunk", decode_chunk)
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    state = _GenerationState(
        noise=torch.zeros(1, 1, len(frame_counts) * LATENT_CHUNK_FRAMES, 1, 1),
        caches=[],
        decode_history=[],
        requested_frames=sum(frame_counts),
    )
    buffer = object.__new__(StreamBuffer)
    buffer.storage = torch.empty(32 * 3, dtype=torch.uint8)
    for index, frames in enumerate(frame_counts):
        slot = {"video": buffer}
        advance = pipeline.advance(state, {}, slot)
        assert advance.written["video"].shape[1] == frames
        assert state.frames_sent == sum(frame_counts[: index + 1])
        is_final = index == len(frame_counts) - 1
        assert advance.done is is_final

        commits = [
            call for call in pipeline.transformer.call_args_list if call.kwargs.get("commit")
        ]
        assert len(commits) == (0 if is_final else 1)
        if commits:
            latent, timestep, *_ = commits[0].args
            assert timestep.item() == 0
            torch.testing.assert_close(latent, decode_chunk.call_args.args[1])
        pipeline.transformer.reset_mock()


@pytest.mark.parametrize("fail_second_chunk", [False, True])
def test_infer_combines_chunks_and_closes_session(
    monkeypatch: pytest.MonkeyPatch, fail_second_chunk: bool
) -> None:
    pipeline = object.__new__(LongLive2Pipeline)
    torch.nn.Module.__init__(pipeline)
    request = DiffusionRequest(0, ["A robot"], VisualGenParams(num_frames=3, frame_rate=12))
    state = _GenerationState(
        noise=torch.empty(0),
        caches=[LayerCache(text=(torch.empty(0), torch.empty(0)))],
        decode_history=[None],
        requested_frames=3,
    )
    calls = Mock()
    timer = calls.timer

    def next_chunk(session: _GenerationState) -> torch.Tensor:
        if session.frames_sent == 0:
            session.frames_sent += 2
            return torch.full((1, 2, 1, 1, 3), 11, dtype=torch.uint8)
        if fail_second_chunk:
            raise RuntimeError("second chunk failed")
        session.frames_sent += 1
        return torch.full((1, 1, 1, 1, 3), 22, dtype=torch.uint8)

    calls.open_session.return_value = (state, None)
    calls.next_chunk.side_effect = next_chunk
    timer.fill.side_effect = lambda output: PipelineOutput(
        video=output.video, frame_rate=output.frame_rate, denoise=1.0
    )
    monkeypatch.setattr(longlive_pipeline, "CudaPhaseTimer", Mock(return_value=timer))
    monkeypatch.setattr(pipeline, "open_session", calls.open_session)
    monkeypatch.setattr(pipeline, "_next_chunk", calls.next_chunk)
    expected_calls = [
        call.timer.mark_pre_start(),
        call.open_session(request, None),
        call.timer.mark_denoise_start(),
        call.next_chunk(state),
        call.next_chunk(state),
    ]
    if fail_second_chunk:
        with pytest.raises(RuntimeError, match="second chunk failed"):
            pipeline.infer(request)
    else:
        output = pipeline.infer(request)
        assert output.video is not None
        assert output.video.shape == (1, 3, 1, 1, 3)
        assert output.video[0, :, 0, 0, 0].tolist() == [11, 11, 22]
        assert output.frame_rate == 12
        assert output.denoise == 1.0
        expected_calls += [
            call.timer.mark_post_start(),
            call.timer.mark_end(),
            call.timer.fill(timer.fill.call_args.args[0]),
        ]
    assert calls.mock_calls == expected_calls
    assert not state.caches
    assert not state.decode_history


def test_vae_chunk_boundary_matches_whole_decode() -> None:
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
