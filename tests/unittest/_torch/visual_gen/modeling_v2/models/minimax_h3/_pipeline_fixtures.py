# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Synthetic pipeline-level tests for MiniMax-H3."""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from PIL import Image

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import pipeline as family_pipeline
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.fasth3.pipeline import (
    FastH3Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline import (
    pipeline as h3_pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
    MiniMaxH3Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import MINIMAX_H3_TEXT_TAG
from tensorrt_llm._torch.visual_gen.offloading import PipelineOffloader
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm.visual_gen.args import AttentionConfig, CpuOffloadConfig, CudaGraphConfig


class _InjectedInterrupt(BaseException):
    pass


class _CheckpointTextEncoder(torch.nn.Module):
    def __init__(self, *, fused: bool, encode_error: type[BaseException] | None = None) -> None:
        super().__init__()
        self.fused = fused
        self._text_encoder_is_fused = fused
        self.encode_error = encode_error
        self.weight = torch.nn.Parameter(torch.full((1 if fused else 65,), 1.0 if fused else 3.0))
        self.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=51))

    @property
    def dtype(self) -> torch.dtype:
        return self.weight.dtype

    @property
    def model(self) -> "_CheckpointTextEncoder":
        return self

    def to(self, *args: object, **kwargs: object) -> "_CheckpointTextEncoder":
        del args, kwargs
        return self

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.encode_error is not None:
            raise self.encode_error("checkpoint encoder failed")
        return input_ids.unsqueeze(-1).float() + self.weight[:1]

    def forward(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        embeds = self.encode(input_ids)
        pixel_values = kwargs.get("pixel_values")
        if pixel_values is not None:
            assert isinstance(pixel_values, torch.Tensor)
            embeds = embeds + pixel_values.sum()
        return SimpleNamespace(hidden_states=(embeds,) * 51)


@contextmanager
def _checkpoint_text_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    offload_config: CpuOffloadConfig,
    *,
    failure: str | None = None,
    execution_device: str = "cpu",
) -> Iterator[tuple[MiniMaxH3Pipeline, dict[str, torch.device]]]:
    loaded_devices: dict[str, torch.device] = {}

    def load_fused(
        pipeline: MiniMaxH3Pipeline, checkpoint_dir: str, device: torch.device
    ) -> _CheckpointTextEncoder:
        del pipeline, checkpoint_dir
        loaded_devices["fused"] = device
        return _CheckpointTextEncoder(fused=True)

    def load_hf(*args: object, **kwargs: object) -> _CheckpointTextEncoder:
        del args, kwargs
        if failure == "load":
            raise RuntimeError("checkpoint loading failed")
        encode_error = {"encode": RuntimeError, "interrupt": _InjectedInterrupt}.get(failure)
        return _CheckpointTextEncoder(fused=False, encode_error=encode_error)

    monkeypatch.setattr(
        h3_pipeline,
        "MiniMaxH3Transformer3DModel",
        lambda *args, **kwargs: torch.nn.Linear(2, 2, bias=False),
    )
    monkeypatch.setattr(h3_pipeline, "text_causal_attention_available", lambda: True)
    monkeypatch.setattr(MiniMaxH3Pipeline, "_load_tensor_parallel_text_encoder", load_fused)
    monkeypatch.setattr(family_pipeline.Qwen3VLForConditionalGeneration, "from_pretrained", load_hf)
    monkeypatch.setattr(
        family_pipeline.Qwen3VLProcessor,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(
            create_mm_token_type_ids=lambda tokens: [[0] * len(tokens[0])]
        ),
    )
    config = DiffusionPipelineConfig(
        model_configs={"transformer": DiffusionModelConfig(pretrained_config=SimpleNamespace())},
        device=execution_device,
        attention=AttentionConfig(backend="VANILLA"),
        cuda_graph=CudaGraphConfig(enable=False),
        cpu_offload_config=offload_config,
    )
    pipeline = MiniMaxH3Pipeline(config)
    try:
        pipeline.load_standard_components(
            "checkpoint",
            torch.device("cuda"),
            skip_components=[
                PipelineComponent.TOKENIZER,
                PipelineComponent.VAE,
                PipelineComponent.AUDIO_VAE,
                PipelineComponent.SCHEDULER,
                PipelineComponent.AUDIO_SCHEDULER,
            ],
        )
        pipeline.initialize_offload_pipeline()
        yield pipeline, loaded_devices
    finally:
        pipeline.offloader.cleanup()


class _FakeMiniMaxH3Transformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(patch_size=(1, 2, 2))
        self.static_context: tuple[torch.Tensor, torch.Tensor] | None = None
        self.static_context_calls = 0
        self.static_context_ignored_flags: list[bool] = []
        self.prepared_static_contexts: dict[bool, object] = {}
        self.seen_static_contexts: list[object] = []
        self.forward_calls = 0
        self.inference_modes: list[bool] = []
        self.attention_timesteps: list[torch.Tensor] = []

    def prepare_static_context(
        self,
        encoder_hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        step_context: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.static_context_calls += 1
        ignored = bool(getattr(step_context, "attention_quant_ignored", False))
        self.static_context_ignored_flags.append(ignored)
        self.static_context = (encoder_hidden_states, position_ids)
        self.prepared_static_contexts[ignored] = self.static_context
        return self.static_context

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        static_context: tuple[torch.Tensor, torch.Tensor],
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.attention_timesteps.append(kwargs["timestep"].clone())
        self.seen_static_contexts.append(static_context)
        if self.static_context_calls == 1:
            assert static_context is self.static_context
        self.forward_calls += 1
        self.inference_modes.append(torch.is_inference_mode_enabled())
        # Non-zero: an all-zero velocity is what _check_denoise_step treats
        # as a corrupt step, so a fake must not emit one.
        return torch.ones_like(hidden_states), torch.ones_like(audio_hidden_states)


class _SyntheticInputs:
    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        # BasePipeline.__init__ is bypassed here, so set the backing attribute
        # that BasePipeline.device reads.
        self.workflow = "fl2va"
        self._device = torch.device("cpu")
        self.pipeline_config = SimpleNamespace(
            visual_gen_mapping=None,
            primary_model_config=SimpleNamespace(
                attention=SimpleNamespace(backend="VANILLA", sparse_attention_config=None)
            ),
        )
        self.offloader = PipelineOffloader(self)
        self.transformer = _FakeMiniMaxH3Transformer()
        self.vae = SimpleNamespace(
            config=SimpleNamespace(latent_channels=2),
            spatial_compression_ratio=2,
        )
        self.audio_vae = SimpleNamespace(
            config=SimpleNamespace(latent_channels=3, sampling_rate=32000)
        )
        self.scheduler = MiniMaxH3Scheduler(shift=12.0)
        self.audio_scheduler = MiniMaxH3Scheduler(shift=3.0)
        self._is_warmup = True
        self._parallel_vae_enabled = False

    def _encode_prompt(
        self,
        prompt: str,
        keyframes: list[Image.Image],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del prompt, keyframes
        return torch.ones(1, 2, 4), torch.full((2,), MINIMAX_H3_TEXT_TAG)

    def _encode_keyframes(
        self,
        keyframes: list[Image.Image],
        latent_height: int,
        latent_width: int,
        generator: torch.Generator,
    ) -> None:
        del keyframes, latent_height, latent_width, generator
        return None

    def _decode_video(
        self,
        rows: torch.Tensor,
        num_condition_rows: int,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
    ) -> torch.Tensor:
        del rows, num_condition_rows, num_latent_frames, latent_height, latent_width
        return torch.zeros(1, 124, 32, 32, 3, dtype=torch.uint8)

    def _decode_audio(self, rows: torch.Tensor, num_audio_latents: int) -> torch.Tensor:
        del rows
        return torch.zeros(1, 2, num_audio_latents * 800)


class SyntheticH3Pipeline(_SyntheticInputs, MiniMaxH3Pipeline):
    pass


class SyntheticFastH3Pipeline(_SyntheticInputs, FastH3Pipeline):
    pass
