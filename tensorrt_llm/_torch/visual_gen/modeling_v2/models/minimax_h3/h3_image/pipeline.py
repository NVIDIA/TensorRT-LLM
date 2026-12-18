# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3-Image text-to-image pipeline for the converted image checkpoint."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import Qwen2Tokenizer

from tensorrt_llm._torch.visual_gen.checkpoints import WeightLoader
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, ExtraParamSchema
from tensorrt_llm._torch.visual_gen.utils import classify_worker_error

from ..components.attention_adapters import H3AttentionRuntime
from ..packing import (
    MINIMAX_H3_CANVAS_MULTIPLE,
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    patchify_video_latents,
    unpatchify_video_tokens,
)
from .image_decoder import MiniMaxH3ImageDecoder
from .packing import DEFAULT_MIN_AREA, MIN_AREA_RANGE, generation_canvas, text_image_positions
from .schedule import NUM_PDD_STEPS, ImagePDDSchedule
from .text_encoder import MiniMaxH3ImageTextEncoder
from .transformer import MiniMaxH3ImageTransformer2DModel


class MiniMaxH3ImagePipeline(BasePipeline):
    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        self.attention_runtime = H3AttentionRuntime()
        super().__init__(pipeline_config)

    def cleanup(self) -> None:
        """Drain GPU work before releasing shared attention resources."""
        super().cleanup()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.attention_runtime.cleanup()

    @property
    def default_generation_params(self) -> dict[str, Any]:
        return dict(
            height=2048,
            width=2048,
            num_frames=1,
            num_inference_steps=NUM_PDD_STEPS,
            guidance_scale=1.0,
            max_sequence_length=4096,
        )

    @property
    def extra_param_specs(self) -> dict[str, ExtraParamSchema]:
        return {
            "min_generation_area": ExtraParamSchema(
                type="int",
                range=MIN_AREA_RANGE,
                default=DEFAULT_MIN_AREA,
                description="Minimum internal canvas area, in pixels, before resizing to the requested output.",
            )
        }

    def _init_transformer(self) -> None:
        config = self.pipeline_config
        if config.cuda_graph.enable:
            raise ValueError("MiniMax-H3-Image does not support cuda_graph_config.enable")
        if config.cache is not None:
            raise ValueError("MiniMax-H3-Image does not support cache_config")
        if config.cpu_offload_config.enable:
            raise ValueError("MiniMax-H3-Image does not support cpu_offload_config.enable")
        mapping = config.visual_gen_mapping or config.mapping
        if mapping.world_size != 1:
            raise ValueError("MiniMax-H3-Image requires a single GPU for all parallel modes")
        if config.attention.quant_attention_config is not None:
            raise ValueError("MiniMax-H3-Image does not support quant_attention_config")
        if config.attention.backend == "TRTLLM" and torch.cuda.get_device_capability() not in (
            (10, 0),
            (10, 3),
        ):
            raise NotImplementedError(
                "MiniMax-H3-Image TRTLLM attention requires SM100 or SM103; use VANILLA"
            )
        model = config.primary_model_config
        # The generic loader discovers transformer/config.json. This repository
        # also publishes converted weights under a *different* subfolder with
        # their own config schema. Do not load raw tensors against that schema.
        cfg = model.pretrained_config
        if getattr(cfg, "_class_name", None) != "MiniMaxH3ImageTransformer2DModel":
            path = Path(cfg._name_or_path) / "transformer_diffusers" / "config.json"
            with path.open() as f:
                cfg = SimpleNamespace(**json.load(f))
            if cfg._class_name != "MiniMaxH3ImageTransformer2DModel":
                raise ValueError(f"Unsupported converted transformer config: {path}")
            model = model.model_copy(update={"pretrained_config": cfg})
        self.transformer = MiniMaxH3ImageTransformer2DModel(
            model, attention_runtime=self.attention_runtime
        )

    def load_transformer_weights(self, checkpoint_dir: str) -> dict[str, torch.Tensor]:
        return WeightLoader(components="transformer_diffusers").load_weights(
            checkpoint_dir, self.mapping
        )

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: set[str] | None = None,
        **kwargs: Any,
    ) -> None:
        skip = set(skip_components or ())
        if "tokenizer" not in skip:
            self.tokenizer = Qwen2Tokenizer.from_pretrained(
                Path(checkpoint_dir) / "tokenizer", local_files_only=True
            )
        if "text_encoder" not in skip:
            encoder = MiniMaxH3ImageTextEncoder.from_pretrained_config(
                checkpoint_dir, self.mapping, device
            )
            encoder.load_weights(
                WeightLoader(components="text_encoder").load_weights(checkpoint_dir, self.mapping)
            )
            self.text_encoder = encoder.eval()
        if "vae" not in skip:
            with (Path(checkpoint_dir) / "vae_diffusers/config.json").open() as f:
                decoder = MiniMaxH3ImageDecoder(SimpleNamespace(**json.load(f)))
            weights = WeightLoader(components="vae_diffusers").load_weights(
                checkpoint_dir, self.mapping
            )
            decoder.load_state_dict(
                {k: v for k, v in weights.items() if k.startswith(("decoder.", "post_quant_conv."))}
            )
            self.vae = decoder.to(device).eval()
        self.scheduler = ImagePDDSchedule(device)

    def prepare_request(self, req: Any) -> None:
        p = req.params
        if p.num_frames not in (None, 1) or p.num_images_per_prompt != 1:
            raise ValueError("MiniMax-H3-Image generates a single image per request")
        if p.num_inference_steps not in (None, NUM_PDD_STEPS):
            raise ValueError("MiniMax-H3-Image uses exactly six learned PDD heads")
        if p.negative_prompt or p.guidance_scale not in (None, 1.0):
            raise ValueError("MiniMax-H3-Image is guidance-distilled and does not support CFG")
        if p.image_reference or p.video_reference or p.audio_reference:
            raise ValueError("This MiniMax-H3-Image pipeline supports text-to-image only")

    def classify_request_failure(self, exc: BaseException) -> str | None:
        return classify_worker_error(exc)

    @property
    def default_warmup_resolutions(self) -> list[tuple[int, int]]:
        return [(2048, 2048)]

    @property
    def default_warmup_num_frames(self) -> list[int]:
        return [1]

    @property
    def default_warmup_steps(self) -> int:
        return NUM_PDD_STEPS

    def warmup_cache_key(self, height: int, width: int, num_frames: int = 1) -> tuple[int, int]:
        return generation_canvas(height, width, DEFAULT_MIN_AREA)

    def request_warmup_cache_key(self, req: Any) -> tuple[int, int]:
        area = (req.params.extra_params or {}).get("min_generation_area")
        return generation_canvas(
            req.params.height, req.params.width, DEFAULT_MIN_AREA if area is None else area
        )

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        # Exercise all learned heads and varying packed text lengths before serving.
        for prompt in ("warmup", " ".join(["warmup"] * 64)):
            self.forward(prompt, height, width, 42)

    @torch.inference_mode()
    def infer(self, req: Any) -> PipelineOutput:
        p = req.params
        prompt = req.prompt
        # The executor represents even one prompt as a list; forward is scalar.
        if isinstance(prompt, list):
            if len(prompt) != 1:
                raise ValueError("MiniMax-H3-Image requires exactly one prompt per request")
            prompt = prompt[0]
        area = (p.extra_params or {}).get("min_generation_area")
        return self.forward(
            prompt,
            p.height,
            p.width,
            p.seed,
            DEFAULT_MIN_AREA if area is None else area,
            p.max_sequence_length,
        )

    @torch.inference_mode()
    def forward(
        self,
        prompt: str,
        height: int,
        width: int,
        seed: int,
        min_generation_area: int = DEFAULT_MIN_AREA,
        max_sequence_length: int = 4096,
    ) -> PipelineOutput:
        """Generate one RGB image from a prompt using the six learned PDD heads.

        Args:
            prompt: Nonempty text conditioning.
            height: Requested output height in pixels.
            width: Requested output width in pixels.
            seed: Seed for CPU-generated initial noise.
            min_generation_area: Minimum internal canvas area before output resizing.
            max_sequence_length: Maximum number of conditioning tokens.

        Returns:
            Output containing a uint8 image of shape [1, height, width, 3].
        """
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("Expected a single nonempty prompt string")
        if not 1 <= max_sequence_length <= 4096:
            raise ValueError("max_sequence_length must be between 1 and 4096")
        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        h, w = generation_canvas(height, width, min_generation_area)
        ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"][:max_sequence_length]
        text = self.text_encoder.encode(torch.tensor(ids, dtype=torch.long, device=self.device))
        ph, pw = h // MINIMAX_H3_CANVAS_MULTIPLE, w // MINIMAX_H3_CANVAS_MULTIPLE
        positions = text_image_positions(len(ids), ph, pw, self.device)
        context = self.prepare_transformer_inputs(
            "prepare_static_context", encoder_hidden_states=text, position_ids=positions
        )
        channels = self.transformer.config.in_channels
        noise = torch.randn(
            1,
            channels,
            ph * 2,
            pw * 2,
            generator=torch.Generator().manual_seed(seed),
            dtype=torch.float32,
            device="cpu",
        )
        rows = patchify_video_latents(noise.unsqueeze(2), (1, 2, 2)).unsqueeze(0).to(self.device)
        timer.mark_denoise_start()
        for i, sigma in self._profile_denoise_steps(self.scheduler.sigmas[:-1]):
            v = self.transformer(
                rows,
                timestep=sigma,
                static_context=self.resolve_transformer_inputs(context),
                pdd_step_index=i,
            )
            rows = self.scheduler.step(i, rows, v)
        timer.mark_post_start()
        latents = unpatchify_video_tokens(rows, 1, ph * 2, pw * 2, channels, (1, 2, 2)).squeeze(2)
        pixels = self.vae(latents).float()
        pixels = (
            pixels * pixels.new_tensor(MINIMAX_H3_PIXEL_STD)[None, :, None, None]
            + pixels.new_tensor(MINIMAX_H3_PIXEL_MEAN)[None, :, None, None]
        )
        if not pixels.isfinite().all():
            raise RuntimeError("Non-finite H3 image decoder output")
        rgb = (pixels.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
        if (h, w) != (height, width):
            resized = Image.fromarray(rgb[0].cpu().numpy()).resize(
                (width, height), Image.Resampling.LANCZOS
            )
            rgb = torch.from_numpy(np.array(resized))[None].to(self.device)
        timer.mark_end()
        return timer.fill(PipelineOutput(image=rgb))
