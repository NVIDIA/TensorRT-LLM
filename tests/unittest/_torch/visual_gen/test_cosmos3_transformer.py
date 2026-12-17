# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for Cosmos3VFMTransformer.

Unit tests load architecture params from ``transformer/config.json`` in the
Cosmos3-Nano checkpoint (random weights). Integration tests load full weights.

Run unit tests:
    pytest tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py -v -s -k Unit

Run all:
    pytest tests/unittest/_torch/visual_gen/test_cosmos3_transformer.py -v -s
"""

import gc
import os
from types import SimpleNamespace

os.environ["TLLM_DISABLE_MPI"] = "1"

import pytest
import torch
from utils.llm_data import get_checkpoint

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import PlpAttention
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plp import fp8 as plp_fp8
from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plp import nvfp4 as plp_nvfp4
from tensorrt_llm._torch.visual_gen.models.cosmos3.parameter_resolver import fill_pretrained_config
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import (
    Cosmos3VFMTransformer,
    Qwen3VLTextRotaryEmbedding,
)
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineComponent, PipelineLoader
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    PlpQuantAttentionConfig,
    TorchCompileConfig,
    VisualGenArgs,
)

pytestmark = [pytest.mark.cosmos3, pytest.mark.usefixtures("disable_cosmos3_guardrails")]


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mpi_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)


@pytest.fixture(autouse=True)
def _cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


DEVICE = "cuda"
DTYPE = torch.bfloat16
_NUM_TRAIN_TIMESTEPS = 1000.0

COSMOS3_FP8_QUANT_CONFIG = {
    "quant_algo": "FP8",
    "dynamic": True,
    "ignore": ["language_model.*", "vae2llm", "llm2vae", "time_embedder.*"],
}

_SKIP_AUX = [
    PipelineComponent.VAE,
    PipelineComponent.SCHEDULER,
    PipelineComponent.TOKENIZER,
]


def _transformer_config_path(checkpoint_dir: str) -> str:
    return os.path.join(checkpoint_dir, "transformer", "config.json")


def _require_checkpoint() -> str:
    checkpoint_dir = get_checkpoint("Cosmos3-Nano")
    config_path = _transformer_config_path(checkpoint_dir)
    if not os.path.isfile(config_path):
        pytest.fail(f"Transformer config not found: {config_path}")
    return checkpoint_dir


def _load_model_config(checkpoint_dir: str, **visual_gen_args) -> DiffusionModelConfig:
    """Build DiffusionModelConfig from ``checkpoint_dir/transformer/config.json``;
    ``visual_gen_args`` are further fields of ``VisualGenArgs``."""
    args = VisualGenArgs(
        model=checkpoint_dir,
        torch_compile_config=TorchCompileConfig(enable=False),
        **visual_gen_args,
    )
    return DiffusionPipelineConfig.from_pretrained(checkpoint_dir, args=args).primary_model_config


def _enable_audio(
    model_config: DiffusionModelConfig,
    *,
    audio_dim: int = 16,
    audio_latent_fps: float = 24.0,
    temporal_compression_factor: int = 1,
) -> DiffusionModelConfig:
    """Pin the audio (sound) modality on with small, test-friendly dimensions.

    The Cosmos3 checkpoint already enables sound by default; this overrides the
    audio dims so random-weight builds stay light and assertions can rely on a
    known ``audio_dim``. The transformer reads audio attributes via ``sound_*``
    fallbacks (see ``Cosmos3VFMTransformer.__init__``), so we set those legacy
    keys. ``pretrained_config`` is a ``SimpleNamespace``, so attributes can be
    set freely.
    """
    cfg = model_config.pretrained_config
    cfg.sound_gen = True
    cfg.sound_dim = audio_dim
    cfg.sound_latent_fps = audio_latent_fps
    cfg.temporal_compression_factor_sound = temporal_compression_factor
    return model_config


def _init_all_weights(model: torch.nn.Module, std: float = 0.02) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and name.endswith(".weight"):
                param.fill_(1.0)
            elif param.numel() > 0:
                torch.nn.init.normal_(param, mean=0.0, std=std)


def _build_random_weight_model(model_config: DiffusionModelConfig) -> Cosmos3VFMTransformer:
    """Instantiate on CUDA with random weights; keep fp32 RoPE/time embed buffers."""
    model = Cosmos3VFMTransformer(model_config=model_config).to(DEVICE).eval()
    _init_all_weights(model)
    model.post_load_weights()
    return model


def _cosmos3_inputs(
    device: str,
    *,
    batch: int = 1,
    channels: int = 16,
    t: int = 1,
    h: int = 8,
    w: int = 8,
    text_len: int = 32,
    max_text_len: int = 64,
    dtype: torch.dtype = DTYPE,
):
    torch.manual_seed(42)
    hidden_states = torch.randn(batch, channels, t, h, w, device=device, dtype=dtype)
    timestep = torch.tensor([500.0], device=device, dtype=torch.float32)
    text_ids = torch.randint(1, 1000, (batch, max_text_len), device=device, dtype=torch.long)
    text_mask = torch.zeros(batch, max_text_len, device=device, dtype=torch.long)
    text_mask[:, :text_len] = 1
    video_shape = (t, h, w)
    return hidden_states, timestep, text_ids, text_mask, video_shape


def _assert_finite_output(out: torch.Tensor, expected_shape: torch.Size) -> None:
    assert out.shape == expected_shape, f"Expected {expected_shape}, got {out.shape}"
    out_f = out.float()
    assert not torch.isnan(out_f).any()
    assert not torch.isinf(out_f).any()


@pytest.mark.integration
class TestCosmos3Unit:
    """Unit tests — Nano architecture from checkpoint config, random weights."""

    @pytest.fixture(autouse=True)
    def _require_cuda(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

    @pytest.fixture(scope="class")
    def cosmos3_model_config(self):
        checkpoint_dir = _require_checkpoint()
        return _load_model_config(checkpoint_dir)

    def test_model_structure(self, cosmos3_model_config):
        cfg = cosmos3_model_config.pretrained_config
        model = Cosmos3VFMTransformer(model_config=cosmos3_model_config)
        assert hasattr(model, "language_model")
        assert hasattr(model, "gen_layers")
        assert len(model.language_model.layers) == cfg.num_hidden_layers
        assert len(model.gen_layers) == cfg.num_hidden_layers
        assert hasattr(model, "vae2llm")
        assert hasattr(model, "llm2vae")
        assert hasattr(model, "time_embedder")
        linear_names = [n for n, m in model.named_modules() if isinstance(m, Linear)]
        assert any("to_q" in n or "qkv_proj" in n for n in linear_names)

    @pytest.mark.high_cuda_memory
    def test_sanity_forward(self, cosmos3_model_config):
        cfg = cosmos3_model_config.pretrained_config
        model = _build_random_weight_model(cosmos3_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel
        )
        with torch.inference_mode():
            out = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
            )
        _assert_finite_output(out.video, hs.shape)

    @pytest.mark.high_cuda_memory
    def test_reset_cache(self, cosmos3_model_config):
        cfg = cosmos3_model_config.pretrained_config
        model = _build_random_weight_model(cosmos3_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel
        )
        with torch.inference_mode():
            out1 = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
            )
            out2 = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
            )
        _assert_finite_output(out1.video, hs.shape)
        _assert_finite_output(out2.video, hs.shape)

    @pytest.mark.high_cuda_memory
    def test_sanity_forward_i2v_mask(self, cosmos3_model_config):
        cfg = cosmos3_model_config.pretrained_config
        model = _build_random_weight_model(cosmos3_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel, t=2
        )
        noisy_frame_mask = torch.zeros(1, 1, 2, 1, 1, device=DEVICE, dtype=DTYPE)
        noisy_frame_mask[:, :, 0, :, :] = 0.0
        noisy_frame_mask[:, :, 1, :, :] = 1.0
        with torch.inference_mode():
            out = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
                noisy_frame_mask=noisy_frame_mask,
            )
        _assert_finite_output(out.video, hs.shape)


@pytest.mark.integration
class TestCosmos3Audio:
    """Audio (sound) modality — Nano architecture, random weights, audio_gen on.

    Loads the Nano transformer config and flips on the audio modality so the
    audio projection heads and sound-token injection path are exercised without
    needing an audio-capable checkpoint.
    """

    AUDIO_DIM = 16
    T_AUDIO = 8

    @pytest.fixture(autouse=True)
    def _require_cuda(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

    @pytest.fixture
    def audio_model_config(self):
        # Function-scoped + freshly loaded so we never mutate a config shared
        # with the video-only test classes.
        checkpoint_dir = _require_checkpoint()
        model_config = _load_model_config(checkpoint_dir)
        return _enable_audio(model_config, audio_dim=self.AUDIO_DIM)

    @pytest.fixture
    def cosmos3_model_config_noaudio(self):
        # The Cosmos3 checkpoint enables sound by default, so explicitly disable
        # it to exercise the video-only construction path.
        checkpoint_dir = _require_checkpoint()
        model_config = _load_model_config(checkpoint_dir)
        model_config.pretrained_config.sound_gen = False
        return model_config

    def test_audio_model_structure(self, audio_model_config):
        model = Cosmos3VFMTransformer(model_config=audio_model_config)
        assert model.audio_gen is True
        assert model.audio_dim == self.AUDIO_DIM
        assert hasattr(model, "audio2llm")
        assert hasattr(model, "llm2audio")
        assert hasattr(model, "audio_modality_embed")
        # audio2llm: audio_dim -> hidden_size, llm2audio: hidden_size -> audio_dim
        assert model.audio2llm.in_features == self.AUDIO_DIM
        assert model.audio2llm.out_features == model.hidden_size
        assert model.llm2audio.in_features == model.hidden_size
        assert model.llm2audio.out_features == self.AUDIO_DIM
        assert model.audio_modality_embed.shape == (model.hidden_size,)

    def test_video_only_model_has_no_audio_heads(self, cosmos3_model_config_noaudio):
        model = Cosmos3VFMTransformer(model_config=cosmos3_model_config_noaudio)
        assert model.audio_gen is False
        assert not hasattr(model, "audio2llm")
        assert not hasattr(model, "llm2audio")

    @pytest.mark.high_cuda_memory
    def test_forward_with_audio(self, audio_model_config):
        cfg = audio_model_config.pretrained_config
        model = _build_random_weight_model(audio_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel
        )
        audio_latents = torch.randn(1, model.audio_dim, self.T_AUDIO, device=DEVICE, dtype=DTYPE)
        with torch.inference_mode():
            out = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
                fps=24.0,
                audio_latents=audio_latents,
            )
        # Video velocity is unchanged in shape; audio velocity mirrors the input.
        _assert_finite_output(out.video, hs.shape)
        assert out.audio is not None
        _assert_finite_output(out.audio, torch.Size([1, model.audio_dim, self.T_AUDIO]))

    @pytest.mark.high_cuda_memory
    def test_forward_without_audio_latents_returns_none(self, audio_model_config):
        """An audio-capable model still returns audio=None when no audio is passed."""
        cfg = audio_model_config.pretrained_config
        model = _build_random_weight_model(audio_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel
        )
        with torch.inference_mode():
            out = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
            )
        _assert_finite_output(out.video, hs.shape)
        assert out.audio is None

    @pytest.mark.high_cuda_memory
    def test_forward_with_audio_multiframe(self, audio_model_config):
        """Audio injection works alongside a multi-frame video sequence."""
        cfg = audio_model_config.pretrained_config
        model = _build_random_weight_model(audio_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel, t=3
        )
        audio_latents = torch.randn(1, model.audio_dim, self.T_AUDIO, device=DEVICE, dtype=DTYPE)
        with torch.inference_mode():
            out = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
                fps=24.0,
                audio_latents=audio_latents,
            )
        _assert_finite_output(out.video, hs.shape)
        _assert_finite_output(out.audio, torch.Size([1, model.audio_dim, self.T_AUDIO]))


@pytest.mark.integration
class TestCosmos3Action:
    """Action modality — Nano architecture, random weights, action_gen on."""

    ACTION_DIM = 64
    T_ACTION = 4
    NUM_DOMAINS = 32

    @pytest.fixture(autouse=True)
    def _require_cuda(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

    @pytest.fixture
    def action_model_config(self):
        checkpoint_dir = _require_checkpoint()
        model_config = _load_model_config(checkpoint_dir)
        cfg = model_config.pretrained_config
        cfg.action_gen = True
        cfg.action_dim = self.ACTION_DIM
        cfg.num_embodiment_domains = self.NUM_DOMAINS
        cfg.sound_gen = False
        return model_config

    @pytest.fixture
    def cosmos3_model_config_noaction(self):
        checkpoint_dir = _require_checkpoint()
        model_config = _load_model_config(checkpoint_dir)
        model_config.pretrained_config.action_gen = False
        model_config.pretrained_config.sound_gen = False
        return model_config

    def test_action_model_structure(self, action_model_config):
        model = Cosmos3VFMTransformer(model_config=action_model_config)
        assert model.action_gen is True
        assert model.action_dim == self.ACTION_DIM
        assert hasattr(model, "action_proj_in")
        assert hasattr(model, "action_proj_out")
        assert hasattr(model, "action_modality_embed")
        assert model.action_modality_embed.shape == (model.hidden_size,)

    def test_video_only_model_has_no_action_heads(self, cosmos3_model_config_noaction):
        model = Cosmos3VFMTransformer(model_config=cosmos3_model_config_noaction)
        assert model.action_gen is False
        assert not hasattr(model, "action_proj_in")
        assert not hasattr(model, "action_proj_out")
        assert not hasattr(model, "action_modality_embed")

    def test_pack_action_rejects_wrong_last_dim(self, action_model_config):
        model = Cosmos3VFMTransformer(model_config=action_model_config)
        action_latents = torch.randn(1, self.T_ACTION, model.action_dim - 1)
        with pytest.raises(ValueError, match="action latent dimension mismatch"):
            model.pack_action(action_latents)

    @pytest.mark.high_cuda_memory
    def test_forward_with_action(self, action_model_config):
        cfg = action_model_config.pretrained_config
        model = _build_random_weight_model(action_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel
        )
        action_latents = torch.randn(1, self.T_ACTION, model.action_dim, device=DEVICE, dtype=DTYPE)
        domain_ids = torch.tensor([7], dtype=torch.long, device=DEVICE)
        with torch.inference_mode():
            out = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
                fps=24.0,
                action_latents=action_latents,
                action_domain_ids=domain_ids,
            )
        _assert_finite_output(out.video, hs.shape)
        assert out.action is not None
        _assert_finite_output(out.action, torch.Size([1, self.T_ACTION, model.action_dim]))

    @pytest.mark.high_cuda_memory
    def test_domain_ids_validated_once_per_request(self, action_model_config):
        """The range check reads a device tensor, so it is a blocking sync. It
        belongs on the first step of a request, not on every denoise step."""
        cfg = action_model_config.pretrained_config
        model = _build_random_weight_model(action_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel
        )
        action_latents = torch.randn(1, self.T_ACTION, model.action_dim, device=DEVICE, dtype=DTYPE)
        domain_ids = torch.tensor([7], dtype=torch.long, device=DEVICE)

        calls = []
        real_validate = model.action_proj_in.validate_domain_ids
        model.action_proj_in.validate_domain_ids = lambda ids: (
            calls.append(ids),
            real_validate(ids),
        )[1]

        def run_step():
            with torch.inference_mode():
                model(
                    hidden_states=hs,
                    timestep=ts / _NUM_TRAIN_TIMESTEPS,
                    raw_timestep=ts,
                    text_ids=text_ids,
                    text_mask=text_mask,
                    video_shape=video_shape,
                    fps=24.0,
                    action_latents=action_latents,
                    action_domain_ids=domain_ids,
                )

        run_step()
        run_step()
        assert len(calls) == 1

        model.reset_cache()
        run_step()
        assert len(calls) == 2

    def test_graph_key_separates_requests_that_differ_only_in_scalars(self, action_model_config):
        """TRT-LLM captures a family of graphs and dispatches by key. fps, the
        action clock and the start offset change the rotary positions without
        changing any tensor shape, so they must discriminate keys or two such
        requests would replay the same graph."""
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
            CUDAGraphRunner,
            CUDAGraphRunnerConfig,
        )

        model = Cosmos3VFMTransformer(model_config=action_model_config)
        runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        model.register_cuda_graph_extra_key_fns(runner)

        base = dict(fps=24.0, action_fps=5.0, action_start_frame_offset=1)
        key = runner.get_graph_key(**base)
        for field, other in (
            ("fps", 16.0),
            ("action_fps", 10.0),
            ("action_start_frame_offset", 0),
        ):
            assert runner.get_graph_key(**{**base, field: other}) != key, field

        # A video-only request keys exactly as before: absent scalars drop out.
        assert runner.get_graph_key(fps=None, action_fps=None) == runner.get_graph_key()

    def test_graph_key_separates_step_precisions(self, action_model_config):
        """The step precision swaps quantization methods at identical shapes, so
        an FP8 step and a 16-bit step must not replay the same graph."""
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
            CUDAGraphRunner,
            CUDAGraphRunnerConfig,
        )
        from tensorrt_llm._torch.visual_gen.models.cosmos3.step_precision import (
            StepPrecisionController,
        )

        model = Cosmos3VFMTransformer(model_config=action_model_config)
        runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        model.register_cuda_graph_extra_key_fns(runner)
        no_policy = runner.get_graph_key()

        # Installed after the runner, as post_load_weights() does.
        model.step_precision_controller = StepPrecisionController(first_steps=3, last_steps=3)
        model.set_denoising_step(step_index=10, num_steps=50)
        fp8 = runner.get_graph_key()
        model.set_denoising_step(step_index=0, num_steps=50)
        a16 = runner.get_graph_key()

        assert fp8 != a16
        assert no_policy not in (fp8, a16)

    @pytest.mark.high_cuda_memory
    def test_action_rope_table_built_once_per_request(self, action_model_config):
        """Chunk size, prompt lengths, fps and the frame offset are fixed for a
        request, so the rotary table is too. Rebuilding it per step costs a
        device-to-host sync per batch element plus an H2D copy of the position
        ids -- for identical numbers."""
        cfg = action_model_config.pretrained_config
        model = _build_random_weight_model(action_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel
        )
        action_latents = torch.randn(1, self.T_ACTION, model.action_dim, device=DEVICE, dtype=DTYPE)
        domain_ids = torch.tensor([7], dtype=torch.long, device=DEVICE)

        calls = []
        real = model._compute_action_rope_freqs
        model._compute_action_rope_freqs = lambda *a, **k: (calls.append(1), real(*a, **k))[1]

        def run_step():
            with torch.inference_mode():
                model(
                    hidden_states=hs,
                    timestep=ts / _NUM_TRAIN_TIMESTEPS,
                    raw_timestep=ts,
                    text_ids=text_ids,
                    text_mask=text_mask,
                    video_shape=video_shape,
                    fps=24.0,
                    action_latents=action_latents,
                    action_domain_ids=domain_ids,
                )

        run_step()
        run_step()
        run_step()
        assert len(calls) == 1

        model.reset_cache()
        run_step()
        assert len(calls) == 2

    @pytest.mark.high_cuda_memory
    def test_forward_with_action_domain_id_out_of_range_raises(self, action_model_config):
        cfg = action_model_config.pretrained_config
        model = _build_random_weight_model(action_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel
        )
        action_latents = torch.randn(1, self.T_ACTION, model.action_dim, device=DEVICE, dtype=DTYPE)
        domain_ids = torch.tensor([self.NUM_DOMAINS], dtype=torch.long, device=DEVICE)
        with (
            torch.inference_mode(),
            pytest.raises(ValueError, match=r"domain_id must be in \[0, \d+\)"),
        ):
            model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
                fps=24.0,
                action_latents=action_latents,
                action_domain_ids=domain_ids,
            )

    @pytest.mark.high_cuda_memory
    def test_forward_without_action_latents_returns_none(self, action_model_config):
        cfg = action_model_config.pretrained_config
        model = _build_random_weight_model(action_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel
        )
        with torch.inference_mode():
            out = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
            )
        _assert_finite_output(out.video, hs.shape)
        assert out.action is None

    @pytest.mark.high_cuda_memory
    def test_forward_with_action_noisy_mask(self, action_model_config):
        cfg = action_model_config.pretrained_config
        model = _build_random_weight_model(action_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel, t=2
        )
        action_latents = torch.randn(1, self.T_ACTION, model.action_dim, device=DEVICE, dtype=DTYPE)
        noisy_mask = torch.ones(1, self.T_ACTION, 1, device=DEVICE, dtype=DTYPE)
        noisy_mask[:, 0, :] = 0.0
        domain_ids = torch.tensor([7], dtype=torch.long, device=DEVICE)
        with torch.inference_mode():
            out = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
                fps=24.0,
                action_latents=action_latents,
                action_domain_ids=domain_ids,
                action_noisy_mask=noisy_mask,
            )
        _assert_finite_output(out.video, hs.shape)
        _assert_finite_output(out.action, torch.Size([1, self.T_ACTION, model.action_dim]))

    @pytest.mark.high_cuda_memory
    def test_forward_with_action_multiframe(self, action_model_config):
        cfg = action_model_config.pretrained_config
        model = _build_random_weight_model(action_model_config)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel, t=3
        )
        action_latents = torch.randn(1, self.T_ACTION, model.action_dim, device=DEVICE, dtype=DTYPE)
        domain_ids = torch.tensor([7], dtype=torch.long, device=DEVICE)
        with torch.inference_mode():
            out = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
                fps=24.0,
                action_latents=action_latents,
                action_domain_ids=domain_ids,
            )
        _assert_finite_output(out.video, hs.shape)
        _assert_finite_output(out.action, torch.Size([1, self.T_ACTION, model.action_dim]))


@pytest.mark.integration
class TestCosmos3TransformerCheckpoint:
    """Load Cosmos3-Nano transformer weights and run a single forward step."""

    @pytest.fixture(scope="class")
    def cosmos3_transformer(self):
        checkpoint_dir = _require_checkpoint()
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        args = VisualGenArgs(
            model=checkpoint_dir,
            torch_compile_config=TorchCompileConfig(enable=False),
        )
        pipeline = PipelineLoader(args).load(skip_warmup=True, skip_components=_SKIP_AUX)
        transformer = pipeline.transformer
        yield transformer
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()

    def test_load_weights_and_forward(self, cosmos3_transformer):
        transformer = cosmos3_transformer
        c = transformer.latent_channel_size
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=c, t=1, h=16, w=16
        )
        transformer.reset_cache()
        with torch.inference_mode():
            out = transformer(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
            )
        _assert_finite_output(out.video, hs.shape)

    @pytest.mark.parametrize("quant_algo", ["FP8", "FP8_PER_CHANNEL_PER_TOKEN"])
    def test_load_fp8_quantization(self, quant_algo: str):
        checkpoint_dir = _require_checkpoint()
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        args = VisualGenArgs(
            model=checkpoint_dir,
            quant_config={**COSMOS3_FP8_QUANT_CONFIG, "quant_algo": quant_algo},
            torch_compile_config=TorchCompileConfig(enable=False),
        )
        pipeline = PipelineLoader(args).load(skip_warmup=True, skip_components=_SKIP_AUX)
        try:
            assert pipeline.pipeline_config.quant_config.quant_algo is not None
            transformer = pipeline.transformer
            c = transformer.latent_channel_size
            hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
                DEVICE, channels=c, t=1, h=8, w=8
            )
            transformer.reset_cache()
            with torch.inference_mode():
                out = transformer(
                    hidden_states=hs,
                    timestep=ts / _NUM_TRAIN_TIMESTEPS,
                    raw_timestep=ts,
                    text_ids=text_ids,
                    text_mask=text_mask,
                    video_shape=video_shape,
                )
            _assert_finite_output(out.video, hs.shape)
        finally:
            del pipeline
            gc.collect()
            torch.cuda.empty_cache()


@pytest.mark.integration
class TestCosmos3PlpAttention:
    """PLP attention reaches Cosmos3 through ``attention_config`` alone: the generation tower
    runs on its kernels, and the causal attention of the understanding tower, which they do
    not take, on the dense CUTEDSL kernels."""

    @pytest.fixture(autouse=True)
    def _require_plp_kernels(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            pytest.skip("The PLP attention kernels require an SM100 or SM103 GPU.")

    @pytest.mark.high_cuda_memory
    @pytest.mark.parametrize("qk_dtype", ["nvfp4", "fp8"])
    def test_generation_attention_runs_on_plp(self, qk_dtype, monkeypatch):
        recipe = PlpQuantAttentionConfig(qk_dtype=qk_dtype)
        model_config = _load_model_config(
            _require_checkpoint(),
            attention_config=AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe),
        )
        cfg = model_config.pretrained_config
        model = _build_random_weight_model(model_config)
        assert all(type(layer.cross_attention.attn) is PlpAttention for layer in model.gen_layers)
        text_layers = [layer.self_attn.attn for layer in model.language_model.layers]
        assert all(type(attn) is PlpAttention for attn in text_layers)
        # The causal calls of the understanding tower, recorded on the dense CUTEDSL backend.
        delegated = []
        for attn in text_layers:
            dense_forward = attn._dense.forward

            def recording_dense(q, k, v, _forward=dense_forward, **kwargs):
                delegated.append(kwargs["attention_mask"])
                return _forward(q, k, v, **kwargs)

            monkeypatch.setattr(attn._dense, "forward", recording_dense)

        # The first launcher of a generation attention call, recorded with its Q and K shapes.
        kernels, name = (
            (plp_nvfp4, "plp_prepare")
            if qk_dtype == "nvfp4"
            else (plp_fp8, "cute_dsl_fmha_plp_fp8_fwd")
        )
        launcher = getattr(kernels, name)
        launched = []

        def recording(q, k, v, *args, **kwargs):
            launched.append((tuple(q.shape), tuple(k.shape)))
            return launcher(q, k, v, *args, **kwargs)

        monkeypatch.setattr(kernels, name, recording)
        hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
            DEVICE, channels=cfg.latent_channel
        )
        with torch.inference_mode():
            out = model(
                hidden_states=hs,
                timestep=ts / _NUM_TRAIN_TIMESTEPS,
                raw_timestep=ts,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=video_shape,
            )
        _assert_finite_output(out.video, hs.shape)
        # One call per generation layer: the generated tokens attend the text and themselves.
        assert len(launched) == len(model.gen_layers)
        assert delegated == [PredefinedAttentionMask.CAUSAL] * len(text_layers)
        assert len(set(launched)) == 1
        (batch, queries, heads, head_dim), (_, keys, _, _) = launched[0]
        assert (batch, heads, head_dim) == (1, cfg.num_attention_heads, cfg.head_dim)
        assert keys > queries


# --- CPU-only coverage: checkpoint config schema compatibility ---


# Distinguishes "attribute absent" from "attribute present and None".
_OMITTED = object()


class TestConfigCompatDefaults:
    """Newer diffusers conversions omit fields older ones carried explicitly."""

    def test_new_schema_gets_defaults(self):
        config = SimpleNamespace(hidden_size=64, rope_axes_dim=[4, 2, 2])
        fill_pretrained_config(config)
        assert config.position_embedding_type == "unified_3d_mrope"
        assert config.max_position_embeddings == 262144
        assert config.temporal_compression_factor == 4
        assert config.temporal_compression_factor_sound == 1

    def test_old_schema_untouched(self):
        # Every field deliberately differs from its compat default, so an
        # overwrite of any one of them fails its assertion.
        config = SimpleNamespace(
            position_embedding_type="rope_3d",
            max_position_embeddings=12345,
            temporal_compression_factor_sound=7,
        )
        fill_pretrained_config(config)
        assert config.position_embedding_type == "rope_3d"
        assert config.max_position_embeddings == 12345
        assert config.temporal_compression_factor_sound == 7

    def test_idempotent(self):
        config = SimpleNamespace(hidden_size=64)
        fill_pretrained_config(config)
        snapshot = vars(config).copy()
        fill_pretrained_config(config)
        assert vars(config) == snapshot

    @pytest.mark.parametrize("rope_scaling", [_OMITTED, None, {}], ids=["omitted", "none", "empty"])
    def test_rope_type_tolerates_missing_rope_scaling(self, rope_scaling: object) -> None:
        """``rope_axes_dim`` alone is a supported shape, so reading ``rope_type``
        must not fail before ``resolve_rope_axes_dim`` gets to honour it.

        ``omitted`` leaves the attribute off entirely, which is the case the
        ``getattr(..., None)`` guard exists for; ``none``/``empty`` only reach the
        ``or {}`` half.
        """
        from tensorrt_llm._torch.visual_gen.models.cosmos3 import transformer_cosmos3 as tf

        config = SimpleNamespace(
            hidden_size=64,
            head_dim=16,
            rope_axes_dim=[4, 2, 2],
            rope_theta=10000.0,
            max_position_embeddings=128,
        )
        if rope_scaling is not _OMITTED:
            config.rope_scaling = rope_scaling
        assert hasattr(config, "rope_scaling") is (rope_scaling is not _OMITTED)
        fill_pretrained_config(config)
        # Construct for real: the point is that __init__ reaches the resolver
        # instead of raising AttributeError on the missing block.
        embedding = tf.Qwen3VLTextRotaryEmbedding(SimpleNamespace(pretrained_config=config))
        assert embedding.rope_type == "default"
        assert embedding.mrope_section == [4, 2, 2]


class TestI2V4StepConfigShape:
    """The Image2Video-4Step conversion drops the audio/action towers
    (``sound_dim: null``, no ``action_*`` keys) and carries newer schema
    fields (``qk_norm_for_text``, ``hidden_act``, nested ``rope_theta``).
    The transformer must construct from that exact key set. CPU-only with
    shrunk dimensions; the real 64B shape is covered by the checkpoint
    integration test."""

    def _reduced_i2v_config(self) -> SimpleNamespace:
        # Key set mirrors the checkpoint's transformer/config.json verbatim;
        # only the sizes are reduced (head_dim 8 -> mrope_section sums to 4).
        return SimpleNamespace(
            attention_bias=False,
            attention_dropout=0.0,
            base_fps=16,
            enable_fps_modulation=True,
            head_dim=8,
            hidden_act="silu",
            hidden_size=32,
            intermediate_size=64,
            latent_channel=4,
            latent_patch_size=2,
            num_attention_heads=4,
            num_hidden_layers=2,
            num_key_value_heads=2,
            patch_latent_dim=16,
            qk_norm_for_text=True,
            rms_norm_eps=1e-6,
            rope_axes_dim=[2, 1, 1],
            rope_scaling={
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
                "rope_theta": 5000000,
                "rope_type": "default",
            },
            rope_theta=5000000,
            sound_dim=None,
            sound_gen=False,
            sound_latent_fps=25,
            timestep_scale=0.001,
            unified_3d_mrope_reset_spatial_ids=True,
            unified_3d_mrope_temporal_modality_margin=15000,
            vocab_size=64,
        )

    def test_constructs_without_audio_or_action_towers(self):
        model_config = DiffusionModelConfig(pretrained_config=self._reduced_i2v_config())
        model = Cosmos3VFMTransformer(model_config)

        assert model.audio_gen is False
        assert model.has_action_weights is False
        assert not hasattr(model, "audio2llm")
        assert not hasattr(model, "audio_modality_embed")
        assert model.base_fps == 16
        assert len(model.gen_layers) == 2


class TestRotaryTablePrecision:
    """The mRoPE angle table must stay fp32-accurate when fp32 GEMMs run in TF32.

    NGC PyTorch images set TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1. Positions above
    2048 do not fit TF32's 10-bit mantissa, so a table built as a K=1 matmul is
    off by radians for late tokens wherever cuBLAS picks a TF32 kernel for that
    shape (Blackwell). The table is an outer product and must not go through a
    GEMM. Checkpoint-free; Nano head_dim and rope axes."""

    HEAD_DIM = 128
    ROPE_AXES = [24, 20, 20]
    # Text tokens (up to 4096) + margin + fps-scaled vision positions land well
    # above 2048. cuBLAS picks a TF32 kernel for the K=1 GEMM only at some
    # problem sizes, so sweep the sizes a Cosmos3 request actually produces.
    SEQUENCE_LENGTHS = [4096, 6240, 8192, 10336, 16384]
    # Text ids are int64; fps-modulated vision, audio and action ids are fp32.
    POSITION_DTYPES = [torch.int64, torch.float32]

    @pytest.fixture(autouse=True)
    def _require_tf32_capable_cuda(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        # TF32 exists from Ampere on. Below that, allow_tf32=True changes
        # nothing and the case would pass without covering the regression.
        if torch.cuda.get_device_capability() < (8, 0):
            pytest.skip("TF32-capable GPU (SM80+) required")

    def _rotary(self) -> Qwen3VLTextRotaryEmbedding:
        pretrained = SimpleNamespace(
            rope_theta=1_000_000.0,
            head_dim=self.HEAD_DIM,
            max_position_embeddings=262_144,
            rope_axes_dim=self.ROPE_AXES,
            rope_scaling=None,
        )
        return Qwen3VLTextRotaryEmbedding(SimpleNamespace(pretrained_config=pretrained))

    @staticmethod
    def _reference_cos_sin(rotary: Qwen3VLTextRotaryEmbedding, position_ids: torch.Tensor):
        """Same math as the module, in float64 and without any matmul."""
        inv = rotary.inv_freq.double()[None, None, :, None]  # [1, 1, D/2, 1]
        pos = position_ids.double()[:, :, None, :]  # [3, B, 1, N]
        freqs = (inv * pos).transpose(2, 3)  # [3, B, N, D/2]
        freqs = rotary.apply_interleaved_mrope(freqs.clone(), rotary.mrope_section)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

    @pytest.mark.parametrize("allow_tf32", [False, True])
    @pytest.mark.parametrize("pos_dtype", POSITION_DTYPES, ids=str)
    @pytest.mark.parametrize("seq_len", SEQUENCE_LENGTHS)
    def test_rotary_table_matches_fp64_under_tf32(
        self, allow_tf32: bool, pos_dtype: torch.dtype, seq_len: int
    ):
        saved = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        try:
            rotary = self._rotary().to(DEVICE)
            ramp = torch.arange(seq_len, dtype=pos_dtype, device=DEVICE)
            position_ids = ramp.expand(3, -1)[:, None, :]
            probe = torch.empty(0, dtype=torch.float32, device=DEVICE)

            cos, sin = rotary(probe, position_ids)
            ref_cos, ref_sin = self._reference_cos_sin(rotary, position_ids)

            # The returned dtype follows the probe, not the position ids.
            assert cos.dtype == probe.dtype
            assert sin.dtype == probe.dtype

            # fp32 evaluates angles of ~4e4 rad with ~6e-8 relative precision, so
            # a few 1e-3 absolute is the honest fp32 floor; TF32 breakage is O(1).
            tol = 5e-3
            assert (cos.double() - ref_cos).abs().max().item() < tol
            assert (sin.double() - ref_sin).abs().max().item() < tol
        finally:
            torch.backends.cuda.matmul.allow_tf32 = saved
