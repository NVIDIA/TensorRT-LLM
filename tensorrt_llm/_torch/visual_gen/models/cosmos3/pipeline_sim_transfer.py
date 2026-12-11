# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-License-Identifier: Apache-2.0
"""Offline causal control-video generation with a bounded request-local KV cache."""

from __future__ import annotations

import json
import math
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize

from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema, RefSlotSpec
from tensorrt_llm._torch.visual_gen.pipeline_registry import register_pipeline

from .defaults import COSMOS3_EXTRA_SPECS, VIDEO_RES_SIZE_INFO, _validate_precomputed_control_hint
from .guardrails import check_video_safety
from .pipeline_cosmos3 import (
    COSMOS3_GENERATOR_OFFLOAD_COMPONENT,
    COSMOS3_REASONER_OFFLOAD_COMPONENT,
    COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT,
    Cosmos3OmniMoTPipeline,
)
from .transfer import CONTROL_DIRECTIVE_TEMPLATE, pad_temporal_frames, uint8_cthw_to_normalized_5d
from .transformer_sim_transfer import Cosmos3SimTransferTransformer, TransferHistory

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.executor import DiffusionRequest

Control = bytes | dict[str, object] | bool | None

SYSTEM_PROMPT = (
    "You are a helpful assistant that generates images or videos following the user's instructions"
    " and control signals (edge maps, blur, depth, or segmentation)."
)


def format_transfer_prompt(
    prompt: str, hint: str, num_frames: int, fps: float, height: int, width: int, emphasize: bool
) -> str:
    fps = round(fps)
    if fps <= 0:
        raise ValueError("Prompt FPS must round to a positive integer")
    try:
        obj = json.loads(prompt)
    except (ValueError, TypeError):
        obj = None
    if isinstance(obj, dict):
        if num_frames > 1:
            obj.update(duration=f"{int(num_frames / fps)}s", fps=float(fps))
        else:
            obj.pop("duration", None)
            obj.pop("fps", None)
        obj["resolution"] = {"H": height, "W": width}
        ratio = next(
            (
                r
                for sizes in VIDEO_RES_SIZE_INFO.values()
                for r, size in sizes.items()
                if size == (width, height)
            ),
            None,
        )
        if ratio is not None:
            obj["aspect_ratio"] = ratio
        formatted = json.dumps(obj)
    else:
        formatted = (
            f"{prompt.strip().rstrip('.')}. The video is {num_frames / fps:.1f} "
            f"seconds long and is of {fps:.0f} FPS. "
            f"This video is of {height}x{width} resolution."
        )
    if emphasize:
        formatted += CONTROL_DIRECTIVE_TEMPLATE.format(hints=hint)
    return formatted


def validate_transfer_control(value: object) -> None:
    """Only precomputed, unit-weight controls are supported by this student."""
    if value is None or value is False:
        return
    if isinstance(value, dict):
        unknown = set(value) - {"control", "control_weight"}
        if unknown:
            raise ValueError(f"Unsupported precomputed-control options: {sorted(unknown)}")
        if value.get("control_weight", 1.0) != 1.0:
            raise ValueError("Sim-Transfer single-control weight must equal 1.0")
    _validate_precomputed_control_hint(value)


def decode_control(
    data: bytes, hint: str, height: int, width: int, num_frames: int
) -> torch.Tensor:
    """Reference direct-resize semantics, retaining only the requested frames."""
    try:
        import av
    except ImportError as exc:
        raise ImportError(
            "Install PyAV (pip install av) to decode Sim-Transfer control videos"
        ) from exc
    if not isinstance(data, bytes):
        raise ValueError("Supply the precomputed control video as encoded bytes")
    modes = {
        "depth": InterpolationMode.BILINEAR,
        "blur": InterpolationMode.BICUBIC,
        "edge": InterpolationMode.NEAREST,
        "seg": InterpolationMode.NEAREST,
    }
    frames = []
    with av.open(BytesIO(data)) as container:
        for frame in container.decode(video=0):
            pixels = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
            if hint == "depth":
                pixels = pixels.float()
            frames.append(
                resize(
                    pixels,
                    [height, width],
                    interpolation=modes[hint],
                    antialias=modes[hint] != InterpolationMode.NEAREST,
                )
            )
            if len(frames) == num_frames:
                break
    if len(frames) != num_frames:
        raise ValueError(f"Control video contains {len(frames)} frames; need {num_frames}")
    return torch.stack(frames, dim=1)


@register_pipeline(
    "Cosmos3NanoSimTransferPipeline",
    hf_ids=["nvidia/Cosmos3-Nano-Sim-Transfer"],
    doc="Causal Cosmos3 control-video generation with bounded KV history.",
)
class Cosmos3NanoSimTransferPipeline(Cosmos3OmniMoTPipeline):
    transformer: Cosmos3SimTransferTransformer

    def resolve_warmup_plan(self) -> tuple[list[tuple[int, int, int]], int]:
        """Skip synthetic warmup, including explicitly configured shapes."""
        # Offline requests provide the control clip; there is no synthetic
        # control-independent warmup request for this pipeline.
        return [], 0

    def _init_transformer(self) -> None:
        self.transformer = Cosmos3SimTransferTransformer(
            self.pipeline_config.model_configs["transformer"]
        )

    def _read_checkpoint_settings(self, checkpoint_dir: str) -> None:
        super()._read_checkpoint_settings(checkpoint_dir)
        index = json.loads((Path(checkpoint_dir) / "model_index.json").read_text())
        self.manifest = index["_cosmos3_nano_sim_bimanual"]
        if self.manifest["schema_version"] != 1:
            raise ValueError("Unsupported Sim-Transfer manifest schema version")
        if self.manifest["chunk_size"] != 1 or not self.manifest["video_temporal_causal"]:
            raise ValueError("Sim-Transfer requires a causal one-frame checkpoint")
        if self.manifest["fixed_step_sampler_config"]["sample_type"] != "sde":
            raise ValueError("Sim-Transfer currently requires the distilled SDE sampler")
        transformer_config = json.loads(
            (Path(checkpoint_dir) / "transformer/config.json").read_text()
        )
        transformer_manifest = transformer_config["cosmos3_nano_sim_bimanual"]
        for key, value in self.manifest.items():
            if key in transformer_manifest and transformer_manifest[key] != value:
                raise ValueError(f"Conflicting Sim-Transfer manifest field: {key}")
        conditioning = transformer_manifest["conditioning"]
        if (
            conditioning["mode"] != "control_video"
            or not conditioning["share_vision_temporal_positions"]
            or conditioning["transfer_control_attention_mode"] != "causal_control_with_rgb_history"
        ):
            raise ValueError("Unsupported Sim-Transfer conditioning contract")
        if (
            self.manifest["latent_patch_size"] != 2
            or self.manifest["vae_spatial_compression_factor"] != 16
            or self.manifest["temporal_compression_factor"] != 4
        ):
            raise ValueError(
                "Sim-Transfer requires patch size 2 and 16x spatial / 4x temporal VAE compression"
            )
        scheduler = json.loads(
            (Path(checkpoint_dir) / "scheduler/scheduler_config.json").read_text()
        )
        if scheduler["fixed_step_sampler_config"] != self.manifest["fixed_step_sampler_config"]:
            raise ValueError(
                "Sim-Transfer manifest and scheduler disagree on the distilled schedule"
            )

    @property
    def default_generation_params(self) -> dict[str, int | float]:
        return dict(
            height=480,
            width=832,
            num_frames=121,
            frame_rate=30.0,
            num_inference_steps=4,
            guidance_scale=1.0,
        )

    @property
    def extra_param_specs(self) -> dict[str, ExtraParamSchema]:
        specs = {
            key: COSMOS3_EXTRA_SPECS[key]
            for key in ("depth", "seg", "edge", "blur", "emphasize_control_in_prompt")
        }
        for hint in ("depth", "seg", "edge", "blur"):
            specs[hint] = specs[hint].model_copy(
                update={
                    "validator": validate_transfer_control,
                    "description": "Precomputed control video as encoded MP4/AVI bytes; weight must be 1.0.",
                }
            )
        specs.update(
            window_frames=ExtraParamSchema(
                type="int",
                default=30,
                description="Total latent-frame KV window, including sinks and current frame.",
            ),
            sink_frames=ExtraParamSchema(
                type="int",
                default=3,
                description="Initial latent-frame pairs retained throughout generation.",
            ),
            max_prompt_tokens=ExtraParamSchema(
                type="int",
                default=4096,
                description="Reject prompts exceeding this token count; never truncate.",
            ),
        )
        return specs

    @property
    def ref_slot_specs(self) -> dict[str, RefSlotSpec]:
        return {}

    def infer(self, req: DiffusionRequest) -> PipelineOutput:
        if req.params.negative_prompt:
            raise ValueError("The distilled Sim-Transfer model does not use a negative prompt")
        if req.params.image_reference or req.params.video_reference:
            raise ValueError("Supply one precomputed depth, seg, edge, or blur control")
        return self.forward(
            prompt=req.prompt,
            height=req.params.height,
            width=req.params.width,
            num_frames=req.params.num_frames,
            frame_rate=req.params.frame_rate,
            seed=req.params.seed,
            guidance_scale=req.params.guidance_scale,
            num_inference_steps=req.params.num_inference_steps,
            **(req.params.extra_params or {}),
        )

    @torch.no_grad()
    def forward(
        self,
        prompt: str | list[str],
        *,
        height: int = 480,
        width: int = 832,
        num_frames: int = 121,
        frame_rate: float = 30.0,
        seed: int = 42,
        window_frames: int = 30,
        sink_frames: int = 3,
        max_prompt_tokens: int = 4096,
        guidance_scale: float = 1.0,
        num_inference_steps: int = 4,
        emphasize_control_in_prompt: bool | None = None,
        **controls: Control,
    ) -> PipelineOutput:
        if isinstance(prompt, list):
            if len(prompt) != 1:
                raise ValueError("Sim-Transfer supports one prompt per request")
            prompt = prompt[0]
        if not isinstance(prompt, str):
            raise ValueError("Sim-Transfer requires a text prompt")
        if (
            height < 1
            or width < 1
            or num_frames < 1
            or not math.isfinite(frame_rate)
            or frame_rate <= 0
        ):
            raise ValueError("Video dimensions, frame count, and FPS must be positive")
        if height % 32 or width % 32:
            raise ValueError("Sim-Transfer dimensions must be multiples of 32")
        schedule = self.manifest["fixed_step_sampler_config"]["t_list"]
        if guidance_scale != 1.0 or num_inference_steps != len(schedule):
            raise ValueError(
                "Sim-Transfer requires guidance_scale=1 and its fixed four-step schedule"
            )
        active = [(k, v) for k, v in controls.items() if v is not None and v is not False]
        if len(active) != 1 or active[0][0] not in ("depth", "seg", "edge", "blur"):
            raise ValueError(
                "Exactly one precomputed depth, seg, edge, or blur control is required"
            )
        hint, control = active[0]
        validate_transfer_control(control)
        if isinstance(control, dict):
            control = control.get("control")
        history = TransferHistory(window_frames, sink_frames, (height // 32) * (width // 32))
        formatted = format_transfer_prompt(
            prompt,
            hint,
            num_frames,
            frame_rate,
            height,
            width,
            emphasize_control_in_prompt is not False,
        )
        ids = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": formatted}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        ids += [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        ]
        if max_prompt_tokens < 1 or len(ids) > max_prompt_tokens:
            raise ValueError(f"Prompt has {len(ids)} tokens; limit is {max_prompt_tokens}")
        if not isinstance(control, bytes):
            raise ValueError("Supply the precomputed control video as encoded bytes")
        if self._is_text_blocked([prompt], None, getattr(self, "safety_checker", None) is not None):
            return PipelineOutput()
        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        with self.offloader.context_if_requested(COSMOS3_REASONER_OFFLOAD_COMPONENT):
            text_kv = self.transformer.encode_text(torch.tensor([ids], device=self.device))
        frames = decode_control(control, hint, height, width, num_frames)
        factor = self.vae_scale_factor_temporal
        processing_frames = ((num_frames - 1 + factor - 1) // factor) * factor + 1
        frames = pad_temporal_frames(frames, processing_frames)
        control_latents = self._encode_video_tensor(
            uint8_cthw_to_normalized_5d(frames, dtype=torch.float32)
        )
        del frames
        timer.mark_denoise_start()
        generated = []
        zero = torch.zeros(1, device=self.device)
        with self.offloader.context_if_requested(COSMOS3_GENERATOR_OFFLOAD_COMPONENT):
            for index in range(control_latents.shape[2]):
                history.trim()
                kwargs = dict(text_kv=text_kv, history=history, frame_index=index, fps=frame_rate)
                prediction, kv = self.transformer.forward_frame(
                    control_latents[:, :, index : index + 1], zero, clean=True, **kwargs
                )
                history.append(kv)
                del prediction, kv
                generator = torch.Generator(device=self.device).manual_seed(seed + index)
                latent = torch.randn(
                    control_latents[:, :, index : index + 1].shape,
                    generator=generator,
                    device=self.device,
                    dtype=self.dtype,
                ).float()
                self.scheduler.set_timesteps(sigmas=list(schedule), device=self.device)
                for timestep in self.scheduler.timesteps:
                    velocity, noisy_kv = self.transformer.forward_frame(
                        latent.to(self.dtype), timestep.reshape(1), clean=False, **kwargs
                    )
                    latent = self.scheduler.step(
                        velocity.float(), timestep, latent, generator=generator, return_dict=False
                    )[0]
                    del velocity, noisy_kv
                latent = latent.to(self.dtype)
                generated.append(latent)
                if index + 1 < control_latents.shape[2]:
                    prediction, kv = self.transformer.forward_frame(
                        latent, zero, clean=True, **kwargs
                    )
                    history.append(kv)
                    del prediction, kv
                del kwargs
        # Drop KV before VAE decode; every request starts with a fresh history.
        del history, text_kv, control_latents
        timer.mark_post_start()
        video = self._decode_latents(torch.cat(generated, dim=2))[:, :num_frames]
        if getattr(self, "safety_checker", None) is not None:
            with self.offloader.context_if_requested(COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT):
                video = check_video_safety(video, self.safety_checker)
        timer.mark_end()
        return timer.fill(PipelineOutput(video=video, frame_rate=frame_rate))
