# SPDX-FileCopyrightText: Copyright (c) 2025-2026 Lightricks Ltd.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: LicenseRef-LTX-2

"""Full-model LTX-2.3 generation: half-resolution CFG, learned x2, LoRA refinement."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import SafetensorError

from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline_registry import register_pipeline
from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.quantization import QuantAlgo

from ..ltx2.ltx2_core.diffusion_steps import EulerDiffusionStep
from ..ltx2.ltx2_core.types import AudioLatentShape, VideoLatentShape, VideoPixelShape
from ..ltx2.ltx2_core.upsampler import upsample_video
from ..ltx2.pipeline_ltx2 import _find_safetensors_files
from ..ltx_common import (
    LTXTwoStageMixin,
    PersistentLoRAWeightCache,
    load_lora_deltas,
    load_spatial_upsampler,
    prepare_video_positions,
)
from .ltx23_core.modality import LTX23Modality
from .pipeline_ltx23 import LTX23Pipeline

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig


_STAGE_2_SIGMAS = (0.909375, 0.725, 0.421875, 0.0)


@register_pipeline("LTX23TwoStagesPipeline")
class LTX23TwoStagesPipeline(LTXTwoStageMixin, LTX23Pipeline):
    """Full-dev-model two-stage generation with BF16, FP8, or NVFP4 weights."""

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        """Validate auxiliary inputs and supported two-stage execution features.

        Args:
            pipeline_config: Generation configuration with fixed distilled LoRA
                and upsampler paths, without caching, CPU offload or runtime LoRA.
        """
        if pipeline_config.extra_attrs.get("workflow", "generation") != "generation":
            raise ValueError("LTX-2.3 two-stage supports generation only.")
        if pipeline_config.quant_config.quant_algo not in (
            None,
            QuantAlgo.FP8,
            QuantAlgo.FP8_BLOCK_SCALES,
            QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN,
            QuantAlgo.NVFP4,
        ):
            raise NotImplementedError("LTX-2.3 two-stage supports BF16, FP8, or NVFP4 weights.")
        if pipeline_config.cache is not None:
            raise NotImplementedError(
                "LTX-2.3 two-stage baseline does not support cache acceleration."
            )
        if pipeline_config.runtime_lora is not None:
            raise NotImplementedError(
                "LTX-2.3 two-stage baseline supports only its fixed distilled LoRA, "
                "not additional runtime LoRA adapters."
            )
        if pipeline_config.cpu_offload_config.enable:
            raise NotImplementedError(
                "LTX-2.3 two-stage baseline requires resident LoRA weight states; "
                "CPU offloading is not supported."
            )
        for key in ("spatial_upsampler_path", "distilled_lora_path"):
            path = pipeline_config.extra_attrs.get(key)
            if not path or not Path(path).exists():
                raise FileNotFoundError(f"pipeline_config.{key}: path does not exist: {path}")
            if not _find_safetensors_files(str(path)):
                raise ValueError(f"pipeline_config.{key}: no safetensors files at {path}")
        self._lora_weights = PersistentLoRAWeightCache([])
        self._lora_models: set[int] = set()
        self._lora_source: dict[str, tuple[int, int]] = {}
        self._distilled_lora_deltas: dict[str, torch.Tensor] = {}
        super().__init__(pipeline_config)

    def _setup_cuda_graphs(self) -> None:
        """Keep original and LoRA-merged weight states in separate CUDA Graphs."""
        if not self.pipeline_config.cuda_graph.enable:
            return
        super()._setup_cuda_graphs()
        self._cuda_graph_runners["transformer"].register_extra_key_fn(
            "ltx23_two_stage_lora_state",
            lambda *args, **kwargs: self._lora_weights.bound_state,
        )

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: list | None = None,
        **kwargs,
    ) -> None:
        """Load base components, the upsampler and CPU LoRA deltas.

        Args:
            checkpoint_dir: Directory containing the base model checkpoint.
            device: Device on which the inference components are loaded.
            skip_components: Base components excluded from this load.
            **kwargs: Additional arguments forwarded to the base loader.
        """
        extra = self.pipeline_config.extra_attrs
        assert self.transformer is not None
        upsampler_path = extra.get("spatial_upsampler_path")
        lora_path = extra.get("distilled_lora_path")
        for path in _find_safetensors_files(str(lora_path)):
            source_stat = Path(path).stat()
            self._lora_source[path] = (source_stat.st_size, source_stat.st_mtime_ns)
        # CPU matrix products overlap Gemma/VAE loads; no collectives in this worker.
        with ThreadPoolExecutor(max_workers=1) as executor:
            lora = executor.submit(
                load_lora_deltas,
                str(lora_path),
                self.transformer,
                self._TRANSFORMER_PREFIX,
                strict=True,
            )
            super().load_standard_components(
                checkpoint_dir, device, skip_components=skip_components, **kwargs
            )
            try:
                self.spatial_upsampler = load_spatial_upsampler(
                    str(upsampler_path), device, self.dtype, strict=True
                ).eval()
            except (OSError, ValueError, RuntimeError, SafetensorError) as exc:
                raise ValueError(
                    f"pipeline_config.spatial_upsampler_path: {upsampler_path}: {exc}"
                ) from exc
            if (
                not self.spatial_upsampler.spatial_upsample
                or self.spatial_upsampler.temporal_upsample
                or self.spatial_upsampler.spatial_scale != 2
            ):
                raise ValueError(
                    f"pipeline_config.spatial_upsampler_path: expected spatial x2 without "
                    f"temporal upsampling: {upsampler_path}"
                )
            try:
                self._distilled_lora_deltas = lora.result()
            except (OSError, ValueError, SafetensorError) as exc:
                raise ValueError(
                    f"pipeline_config.distilled_lora_path: {lora_path}: {exc}"
                ) from exc
            if not self._distilled_lora_deltas:
                raise ValueError("Distilled LoRA did not match any LTX-2.3 transformer weights.")

    _stage_2_sigmas = _STAGE_2_SIGMAS

    @property
    def resolution_multiple_of(self) -> tuple[int, int]:
        return (64, 64)

    def validate_resolution(self, height: int, width: int, num_frames: int) -> None:
        """Validate half-resolution tokens before prompt encoding or warmup."""
        super().validate_resolution(height, width, num_frames)
        shape = VideoLatentShape.from_pixel_shape(
            VideoPixelShape(
                batch=1, frames=num_frames, height=height // 2, width=width // 2, fps=1
            ),
            latent_channels=1,
        )
        parallel = self.pipeline_config.parallel
        divisor = parallel.ulysses_size * parallel.ring_size
        tokens = shape.frames * shape.height * shape.width
        if tokens % divisor:
            raise ValueError(
                f"LTX-2.3 stage-1 video token count {tokens} must be divisible by "
                f"sequence parallel size {divisor}."
            )

    @torch.inference_mode()
    def forward(
        self,
        prompt: str | list[str],
        seed: int,
        negative_prompt: str | list[str] | None = None,
        height: int = 512,
        width: int = 768,
        num_frames: int = 121,
        frame_rate: float = 24.0,
        num_inference_steps: int = 40,
        guidance_scale: float = 4.0,
        guidance_rescale: float = 0.0,
        output_type: str = "pt",
        max_sequence_length: int = 1024,
    ) -> PipelineOutput:
        """Generate video at the requested resolution using two denoising stages.

        Stage 1 uses half the requested height and width with CFG. Stage 2
        upsamples and refines video with distilled LoRA while preserving audio.
        ``output_type`` selects decoded tensors (``pt``) or final latents.
        """
        self.validate_resolution(height, width, num_frames)
        if not isinstance(prompt, str) and len(prompt) != 1:
            raise ValueError("LTX-2.3 two-stage baseline supports one prompt per request.")
        if output_type not in ("pt", "latent"):
            raise ValueError("output_type must be 'pt' or 'latent'.")
        return super().forward(
            prompt=prompt,
            seed=seed,
            negative_prompt=negative_prompt,
            height=height // 2,
            width=width // 2,
            num_frames=num_frames,
            frame_rate=frame_rate,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            guidance_rescale=guidance_rescale,
            output_type=output_type,
            max_sequence_length=max_sequence_length,
        )

    def _decode_denoise_output(
        self,
        *,
        latents: torch.Tensor,
        audio_latents: torch.Tensor,
        video_shape: VideoLatentShape,
        audio_shape: AudioLatentShape,
        video_context: torch.Tensor,
        audio_context: torch.Tensor,
        context_mask: torch.Tensor | None,
        generator: torch.Generator,
        timer: CudaPhaseTimer,
        frame_rate: float,
        output_type: str,
    ) -> PipelineOutput:
        """Upsample and refine stage-1 latents, restore weights, then decode.

        ``latents`` and ``audio_latents`` are BF16 patch sequences with layout
        ``[batch, tokens, channels]``. The shape objects describe their unpacked
        layouts; contexts and their mask are reused as conditioning in stage 2.
        Original transformer weights are restored even if refinement fails.
        """
        video = self.video_patchifier.unpatchify(latents, video_shape)
        input_shape = video.shape
        video = upsample_video(
            video, self.video_decoder.per_channel_statistics, self.spatial_upsampler
        )
        expected = (*input_shape[:-2], input_shape[-2] * 2, input_shape[-1] * 2)
        if tuple(video.shape) != expected:
            raise ValueError(
                f"LTX-2.3 spatial upsampler returned {tuple(video.shape)}, expected {expected}."
            )
        assert self.scheduler is not None
        offset = len(self.scheduler.timesteps)
        dispatchers = self._transformer_quant_dispatchers
        dispatcher = dispatchers["transformer"] if "transformer" in dispatchers else None
        assert self.transformer is not None
        models = (
            {id(self.transformer): self.transformer}
            if dispatcher is None
            else {
                id(model): model
                for model in (
                    dispatcher.select(offset + index)
                    for index in range(len(self._stage_2_sigmas) - 1)
                )
            }
        )
        needed = [model for key, model in models.items() if key not in self._lora_models]
        if needed:
            if not self._distilled_lora_deltas:
                for path, identity in self._lora_source.items():
                    source_stat = Path(path).stat()
                    if (source_stat.st_size, source_stat.st_mtime_ns) != identity:
                        raise RuntimeError(f"Distilled LoRA source changed after loading: {path}")
                self._distilled_lora_deltas = load_lora_deltas(
                    self.pipeline_config.extra_attrs["distilled_lora_path"],
                    needed[0],
                    self._TRANSFORMER_PREFIX,
                    strict=True,
                )
            for model in needed:
                cache = PersistentLoRAWeightCache.build(
                    model, self._distilled_lora_deltas, requantize_fp4=True
                )
                if cache.applied_count != len(self._distilled_lora_deltas):
                    raise ValueError(
                        f"Applied {cache.applied_count}/{len(self._distilled_lora_deltas)} LTX-2.3 LoRA deltas."
                    )
                self._lora_weights.extend(cache)
                self._lora_models.add(id(model))
            self._distilled_lora_deltas.clear()
        previous_forced = self._forced_quant_ignore_key
        try:
            if self._is_warmup:
                self._forced_quant_ignore_key = None
            self._lora_weights.bind_merged()
            with self.transformer_quant_stage(ignore_steps_offset=offset):
                latents, video_shape = self._refine_video(
                    video,
                    audio_latents=audio_latents,
                    audio_shape=audio_shape,
                    video_context=video_context,
                    audio_context=audio_context,
                    context_mask=context_mask,
                    generator=generator,
                    frame_rate=frame_rate,
                )
        finally:
            self._lora_weights.bind_original()
            self._forced_quant_ignore_key = previous_forced
        # End denoising after both stages, before final video/audio decode.
        timer.mark_post_start()
        return super()._decode_denoise_output(
            latents=latents,
            audio_latents=audio_latents,
            video_shape=video_shape,
            audio_shape=audio_shape,
            video_context=video_context,
            audio_context=audio_context,
            context_mask=context_mask,
            generator=generator,
            timer=timer,
            frame_rate=frame_rate,
            output_type=output_type,
        )

    def _refine_video(
        self,
        video: torch.Tensor,
        *,
        audio_latents: torch.Tensor,
        audio_shape: AudioLatentShape,
        video_context: torch.Tensor,
        audio_context: torch.Tensor,
        context_mask: torch.Tensor | None,
        generator: torch.Generator,
        frame_rate: float,
    ) -> tuple[torch.Tensor, VideoLatentShape]:
        """Denoise upsampled video while retaining stage-1 audio and conditions.

        Args:
            video: BF16 upsampled latents in ``[batch, channels, frames, height,
                width]`` layout; the input tensor is not modified in place.
            audio_latents: Frozen BF16 audio patches [batch, tokens, channels].
            audio_shape: Shape of the unpatchified audio.
            video_context: BF16 video text features [batch, text_tokens, channels].
            audio_context: BF16 audio text features [batch, text_tokens, channels].
            context_mask: Optional text padding mask.
            generator: Request-local noise generator.
            frame_rate: Frame rate used to express video positions in seconds.

        Returns:
            Refined video patches and their updated latent shape.
        """
        shape = VideoLatentShape.from_torch_shape(video.shape)
        assert self.transformer is not None
        positions = prepare_video_positions(self.video_patchifier, shape, frame_rate, self.device)
        audio_positions = self.audio_patchifier.get_patch_grid_bounds(
            audio_shape, device=self.device
        )
        sigmas = torch.tensor(_STAGE_2_SIGMAS, device=self.device, dtype=torch.float32)
        working = self.video_patchifier.patchify(video)
        noise = torch.randn(
            working.shape, generator=generator, device=working.device, dtype=working.dtype
        )
        working = torch.lerp(working.float(), noise.float(), sigmas[0]).to(working.dtype)
        # Upstream noises a frozen audio spec with scale=0. Consume that draw too
        # so the shared generator reaches VAE decode at the same RNG state.
        torch.randn(
            audio_latents.shape,
            device=self.device,
            dtype=audio_latents.dtype,
            generator=generator,
        )
        text_cache = self.prepare_transformer_inputs(
            "prepare_text_cache",
            video_context=video_context,
            video_context_mask=context_mask,
            video_positions=positions,
            audio_context=audio_context,
            audio_context_mask=context_mask,
            audio_positions=audio_positions,
            dtype=self.dtype,
        )
        step = EulerDiffusionStep()
        frozen_sigma = torch.zeros(working.shape[0], device=self.device, dtype=sigmas.dtype)
        # Frozen audio still conditions video, with its own timestep and sigma at zero.
        audio_mod = LTX23Modality(
            latent=audio_latents,
            timesteps=frozen_sigma,
            sigma=frozen_sigma,
            positions=audio_positions,
            context=audio_context,
            context_mask=context_mask,
        )
        for index, sigma in self._profile_denoise_steps(sigmas[:-1]):
            with nvtx_range(f"ltx23_stage2_step_{index}"):
                timestep = sigma.expand(working.shape[0])
                video_mod = LTX23Modality(
                    latent=working,
                    timesteps=timestep,
                    sigma=timestep,
                    cross_modality_sigma=frozen_sigma,
                    positions=positions,
                    context=video_context,
                    context_mask=context_mask,
                )
                velocity, _ = self.transformer(
                    video=video_mod,
                    # Cross-modality gates use the other stream's sigma.
                    audio=replace(audio_mod, cross_modality_sigma=timestep),
                    text_cache=self.resolve_transformer_inputs(text_cache),
                    timestep=sigma.new_tensor(0.0),
                )
                assert velocity is not None
                # Match upstream's BF16 X0Model and to_velocity rounding boundaries.
                denoised = (working.float() - velocity.float() * sigma).to(working.dtype)
                working = step.step(working, denoised, sigmas, index)
        return working, shape
