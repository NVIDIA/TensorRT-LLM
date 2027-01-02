# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import (
    AdvanceResult,
    BasePipeline,
    SessionCapabilities,
    SessionStreamSpec,
)
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._torch.visual_gen.utils import make_noise_generator
from tensorrt_llm.llmapi.utils import download_hf_partial

from ..checkpoint import WAN_COMPONENTS_ID, WAN_COMPONENTS_REVISION, load_denoiser_weights
from ..denoiser import LATENT_CHANNELS, LATENT_CHUNK_FRAMES, LayerCache, LongLiveDenoiser
from .scheduler import LongLiveScheduler

if TYPE_CHECKING:
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan

    from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
    from tensorrt_llm._torch.visual_gen.executor import DiffusionRequest
    from tensorrt_llm._torch.visual_gen.slot_pool import DeliverySlot

SPATIAL_SCALE = 16
TEMPORAL_SCALE = 4
CHUNK_FRAMES = LATENT_CHUNK_FRAMES * TEMPORAL_SCALE
# Match the default 128 latent frames in the upstream inference configuration.
MAX_FRAMES = 128 * TEMPORAL_SCALE - (TEMPORAL_SCALE - 1)
PROMPT_TOKENS = 512
DEFAULT_HEIGHT = 704
DEFAULT_WIDTH = 1280
MAX_PIXELS = DEFAULT_HEIGHT * DEFAULT_WIDTH


class _InvalidLongLiveRequest(ValueError):
    """A request contains an input that the checkpoint cannot use."""


def _decode_chunk(
    vae: AutoencoderKLWan,
    latents: torch.Tensor,
    history: list[torch.Tensor | str | None],
    first: bool,
) -> torch.Tensor:
    from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

    projected = vae.post_quant_conv(latents)
    decoded = [
        vae.decoder(frame, feat_cache=history, feat_idx=[0], first_chunk=first and index == 0)
        for index, frame in enumerate(projected.split(1, dim=2))
    ]
    pixels = torch.cat(decoded, dim=2)
    patch_size = vae.config.get("patch_size")
    if patch_size is not None:
        pixels = unpatchify(pixels, patch_size)
    return pixels


@dataclass
class _GenerationState:
    noise: torch.Tensor
    caches: list[LayerCache]
    decode_history: list[torch.Tensor | str | None]
    requested_frames: int
    latent_offset: int = 0
    frames_sent: int = 0


class LongLive2Pipeline(BasePipeline):
    """Generate one causal Wan2.2 chunk per VisualGen session advance."""

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        """Create the BF16 pipeline for the resolved VisualGen configuration."""
        parallel = pipeline_config.parallel
        attention = pipeline_config.attention
        vae_quant = pipeline_config.vae_conv_quant_config
        checks = (
            (
                "parallel_config",
                pipeline_config.mapping.world_size != 1
                or parallel.n_workers != 1
                or parallel.parallel_vae_size != 1,
            ),
            ("quant_config.quant_algo", pipeline_config.quant_config.quant_algo is not None),
            (
                "vae_conv_quant_config.quant_algo",
                vae_quant is not None and vae_quant.quant_algo is not None,
            ),
            ("attention_config.backend", attention.backend != "VANILLA"),
            (
                "attention_config.sparse_attention_config",
                attention.sparse_attention_config is not None,
            ),
            (
                "attention_config.quant_attention_config",
                attention.quant_attention_config is not None,
            ),
            ("cpu_offload_config.enable", pipeline_config.cpu_offload_config.enable),
            ("cache_config", pipeline_config.cache is not None),
            ("runtime_lora_config", pipeline_config.runtime_lora is not None),
            ("cuda_graph_config.enable", pipeline_config.cuda_graph.enable),
            ("torch_compile_config.enable", pipeline_config.torch_compile.enable),
        )
        unsupported = ", ".join(name for name, enabled in checks if enabled)
        if unsupported:
            raise ValueError(
                "LongLive 2.0 requires one GPU, eager BF16, and dense attention. "
                f"Unsupported settings: {unsupported}."
            )
        super().__init__(pipeline_config)

    def _init_transformer(self) -> None:
        self.transformer = LongLiveDenoiser()

    def load_transformer_weights(self, checkpoint_dir: str) -> dict[str, torch.Tensor]:
        return load_denoiser_weights(checkpoint_dir)

    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        self.transformer.to(dtype=self.dtype)
        self.transformer.load_state_dict(weights, strict=True)
        self.transformer.eval().requires_grad_(False)

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: list | None = None,
        **kwargs: Any,
    ) -> None:
        from diffusers import AutoencoderKLWan
        from transformers import AutoTokenizer, UMT5EncoderModel

        skip = set(skip_components or ())
        folders = (
            PipelineComponent.TEXT_ENCODER,
            PipelineComponent.TOKENIZER,
            PipelineComponent.VAE,
        )
        required = [component for component in folders if component not in skip]
        if not required:
            return
        source = Path(checkpoint_dir)
        local_components = [
            component for component in required if (source / component.value).is_dir()
        ]
        if local_components and len(local_components) != len(required):
            missing = ", ".join(
                component.value for component in required if component not in local_components
            )
            raise ValueError(f"Local LongLive 2.0 bundle is missing Wan components: {missing}.")
        if not local_components:
            source = download_hf_partial(
                WAN_COMPONENTS_ID,
                allow_patterns=[f"{component.value}/*" for component in required],
                revision=WAN_COMPONENTS_REVISION,
            )
        if PipelineComponent.TOKENIZER in required:
            self.tokenizer = AutoTokenizer.from_pretrained(source, subfolder="tokenizer")
        if PipelineComponent.TEXT_ENCODER in required:
            self.text_encoder = (
                UMT5EncoderModel.from_pretrained(source, subfolder="text_encoder", dtype=self.dtype)
                .eval()
                .requires_grad_(False)
                .to(device)
            )
        if PipelineComponent.VAE in required:
            self.vae = (
                AutoencoderKLWan.from_pretrained(source, subfolder="vae", torch_dtype=self.dtype)
                .eval()
                .requires_grad_(False)
                .to(device)
            )
            self._decoder_cache_size = sum(
                isinstance(module, torch.nn.Conv3d) for module in self.vae.decoder.modules()
            )
            self.register_buffer(
                "_latent_mean",
                torch.tensor(
                    self.vae.config.latents_mean, device=device, dtype=self.vae.dtype
                ).view(1, -1, 1, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "_latent_inv_std",
                torch.tensor(self.vae.config.latents_std, device=device, dtype=self.vae.dtype)
                .reciprocal()
                .view(1, -1, 1, 1, 1),
                persistent=False,
            )

    @property
    def default_generation_params(self) -> dict:
        return dict(
            height=DEFAULT_HEIGHT,
            width=DEFAULT_WIDTH,
            num_frames=61,
            num_inference_steps=4,
            guidance_scale=1.0,
            frame_rate=24.0,
            max_sequence_length=PROMPT_TOKENS,
        )

    @property
    def resolution_multiple_of(self) -> tuple[int, int]:
        multiple = SPATIAL_SCALE * 2
        return multiple, multiple

    @property
    def supports_sessions(self) -> bool:
        return True

    def prepare_request(self, req: DiffusionRequest) -> None:
        params = req.params
        try:
            self.validate_resolution(params.height, params.width, params.num_frames)
        except ValueError as exc:
            raise _InvalidLongLiveRequest(str(exc)) from exc
        if params.height * params.width > MAX_PIXELS:
            raise _InvalidLongLiveRequest(
                f"LongLive 2.0 supports up to {MAX_PIXELS} pixels per frame."
            )
        if params.num_frames > MAX_FRAMES:
            raise _InvalidLongLiveRequest(
                f"LongLive 2.0 supports at most {MAX_FRAMES} video frames."
            )
        if len(req.prompt) != 1 or not req.prompt[0].strip() or params.num_images_per_prompt != 1:
            raise _InvalidLongLiveRequest(
                "LongLive 2.0 requires one non-empty prompt and one video per request."
            )
        if params.guidance_scale != 1.0 or params.negative_prompt:
            raise _InvalidLongLiveRequest(
                "LongLive 2.0 requires guidance_scale=1.0 and an empty negative prompt."
            )
        if params.num_inference_steps != 4:
            raise _InvalidLongLiveRequest(
                "The LongLive 2.0 BF16 checkpoint uses four denoising steps."
            )
        if not 1 <= params.max_sequence_length <= PROMPT_TOKENS:
            raise _InvalidLongLiveRequest(
                f"max_sequence_length must be between 1 and {PROMPT_TOKENS}."
            )
        if params.image_reference or params.video_reference or params.audio_reference:
            raise _InvalidLongLiveRequest("LongLive 2.0 supports text-to-video generation.")

    def classify_request_failure(self, exc: BaseException) -> str | None:
        if isinstance(exc, _InvalidLongLiveRequest):
            return "client"
        return super().classify_request_failure(exc)

    def session_capabilities(self, req: DiffusionRequest) -> SessionCapabilities:
        self.prepare_request(req)
        params = req.params
        length = math.ceil((params.num_frames + TEMPORAL_SCALE - 1) / CHUNK_FRAMES)
        return SessionCapabilities(
            length=length,
            streams=(
                SessionStreamSpec(
                    name="video",
                    kind="video",
                    dtype=torch.uint8,
                    max_shape=(
                        1,
                        min(CHUNK_FRAMES, params.num_frames),
                        params.height,
                        params.width,
                        3,
                    ),
                    rate=params.frame_rate,
                    placement="device",
                ),
            ),
        )

    def _encode_prompt(self, prompt: str, max_length: int) -> torch.Tensor:
        import ftfy

        prompt = " ".join(html.unescape(html.unescape(ftfy.fix_text(prompt))).split())
        tokens = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        hidden = self.text_encoder(**tokens).last_hidden_state
        hidden = hidden.masked_fill(~tokens.attention_mask.bool().unsqueeze(-1), 0)
        return torch.nn.functional.pad(hidden, (0, 0, 0, PROMPT_TOKENS - max_length)).to(self.dtype)

    def open_session(
        self, req: DiffusionRequest, initial_slot: DeliverySlot | None
    ) -> tuple[_GenerationState, AdvanceResult]:
        caps = self.session_capabilities(req)
        params = req.params
        prompt = self._encode_prompt(req.prompt[0], params.max_sequence_length)
        generator = make_noise_generator(params.seed, self.device)
        # Match the reference RNG layout [batch, latent frames, channels, height, width].
        noise = torch.randn(
            (
                1,
                caps.length * LATENT_CHUNK_FRAMES,
                LATENT_CHANNELS,
                params.height // SPATIAL_SCALE,
                params.width // SPATIAL_SCALE,
            ),
            device=generator.device,
            dtype=self.dtype,
            generator=generator,
        ).to(self.device)
        state = _GenerationState(
            noise=noise.permute(0, 2, 1, 3, 4),
            caches=self.transformer.new_cache(prompt),
            decode_history=[None] * self._decoder_cache_size,
            requested_frames=params.num_frames,
        )
        event = torch.cuda.Event()
        event.record()
        return state, AdvanceResult(event=event)

    def _next_chunk(self, state: _GenerationState) -> torch.Tensor:
        start = state.latent_offset
        end = start + LATENT_CHUNK_FRAMES
        latent = state.noise[:, :, start:end].contiguous()
        scheduler = LongLiveScheduler()
        device_timesteps = scheduler.timesteps.to(self.device)
        rotary = self.transformer.rotary(latent, start)
        for index, _ in self._profile_denoise_steps(scheduler.timesteps):
            flow = self.transformer(latent, device_timesteps[index], rotary, state.caches)
            assert flow is not None
            latent = scheduler.step(flow, latent)

        if end < state.noise.size(2):
            self.transformer(
                latent, device_timesteps.new_zeros(()), rotary, state.caches, commit=True
            )

        pixels = _decode_chunk(
            self.vae,
            latent.to(self.vae.dtype) / self._latent_inv_std + self._latent_mean,
            state.decode_history,
            first=start == 0,
        )
        pixels = pixels[:, :, : state.requested_frames - state.frames_sent]
        # Match the reference conversion, which truncates pixels to uint8.
        video = (
            pixels.permute(0, 2, 3, 4, 1).float().add_(1).mul_(127.5).clamp_(0, 255).to(torch.uint8)
        )
        state.latent_offset = end
        state.frames_sent += video.size(1)
        return video

    def advance(
        self, state: _GenerationState, inputs: dict, slot: DeliverySlot | None
    ) -> AdvanceResult:
        video = self._next_chunk(state)
        written = {}
        if slot is not None:
            written["video"] = slot["video"].view(tuple(video.shape), video.dtype)
            written["video"].copy_(video)
        event = torch.cuda.Event()
        event.record()
        return AdvanceResult(
            written=written, event=event, done=state.frames_sent == state.requested_frames
        )

    def close_session(self, state: _GenerationState) -> None:
        state.caches.clear()
        state.decode_history.clear()

    def infer(self, req: DiffusionRequest) -> PipelineOutput:
        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        state, _ = self.open_session(req, None)
        try:
            timer.mark_denoise_start()
            chunks = []
            # Denoise time includes each chunk's VAE decode and pixel conversion.
            while state.frames_sent < state.requested_frames:
                chunks.append(self._next_chunk(state))
            timer.mark_post_start()
            video = torch.cat(chunks, dim=1)
            timer.mark_end()
            return timer.fill(PipelineOutput(video=video, frame_rate=req.params.frame_rate))
        finally:
            self.close_session(state)
