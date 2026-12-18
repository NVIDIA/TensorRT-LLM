# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-License-Identifier: Apache-2.0
# Reference: vllm-project/vllm-omni at 4f62d6809d8082040aa79d18c8d44f3bab3e833b
# vllm_omni/diffusion/models/cosmos3_nano_sim_bimanual/pipeline_cosmos3_nano_sim_transfer.py
"""Offline causal control-video generation with a bounded request-local KV cache."""

from __future__ import annotations

import json
import math
from io import BytesIO
from typing import TYPE_CHECKING

import torch
from diffusers.utils.torch_utils import randn_tensor
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize

from tensorrt_llm._torch.visual_gen.attention.backends.cudnn import CuDNNAttention
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema, RefSlotSpec
from tensorrt_llm._torch.visual_gen.pipeline_registry import register_pipeline
from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
    TransformerQuantSchedule,
)
from tensorrt_llm._torch.visual_gen.utils import make_noise_generator
from tensorrt_llm.logger import logger

from .defaults import (
    COSMOS3_DEFAULT_RESOLUTION_TEMPLATE,
    COSMOS3_DURATION_TEMPLATE,
    COSMOS3_EXTRA_SPECS,
    _validate_precomputed_control_hint,
    find_closest_target_size,
)
from .guardrails import check_video_safety
from .parameter_resolver import SIM_TRANSFER_HINTS, Cosmos3TransferSettings
from .pipeline_cosmos3 import (
    COSMOS3_GENERATOR_OFFLOAD_COMPONENT,
    COSMOS3_REASONER_OFFLOAD_COMPONENT,
    COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT,
    Cosmos3OmniMoTPipeline,
    _aspect_ratio_bucket,
)
from .sampling import SamplingSchedule
from .transfer import CONTROL_DIRECTIVE_TEMPLATE, pad_temporal_frames, uint8_cthw_to_normalized_5d
from .transformer_sim_transfer import Cosmos3SimTransferTransformer, TransferHistory

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.executor import DiffusionRequest

Control = bytes | dict[str, object] | bool | None

MAX_CONTROL_FRAME_PIXELS = 3840 * 2160
MAX_CONTROL_CLIP_BYTES = 4 * 1024**3


def validate_control_budget(
    source_width: int, source_height: int, height: int, width: int, num_frames: int
) -> None:
    """Bound source-frame decoding and aggregate resized storage before allocation."""
    if source_width * source_height > MAX_CONTROL_FRAME_PIXELS:
        raise ValueError("Sim-Transfer control frames may contain at most 3840x2160 pixels")
    # Depth resize uses FP32; reserve that larger footprint for every control type.
    if height * width * num_frames * 3 * 4 > MAX_CONTROL_CLIP_BYTES:
        raise ValueError("Sim-Transfer resized control clip exceeds the 4 GiB decoded-media budget")


SYSTEM_PROMPT = (
    "You are a helpful assistant that generates images or videos following the user's instructions"
    " and control signals (edge maps, blur, depth, or segmentation)."
)


def format_transfer_prompt(
    prompt: str, hint: str, num_frames: int, fps: float, height: int, width: int, emphasize: bool
) -> str:
    """Apply clip metadata and an optional control directive to the prompt.

    Args:
        prompt: Caption text or a JSON object containing caption metadata.
        hint: Precomputed control type: depth, seg, edge, or blur.
        num_frames: Requested output frame count.
        fps: Output frame rate, rounded for the prompt template.
        height: Output height in pixels.
        width: Output width in pixels.
        emphasize: Whether to append the control directive.

    Returns:
        Serialized prompt metadata followed by the optional directive.
    """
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
        obj["aspect_ratio"] = _aspect_ratio_bucket(height, width)
        formatted = json.dumps(obj)
    else:
        formatted = (
            f"{prompt.strip().rstrip('.')}. "
            + COSMOS3_DURATION_TEMPLATE.format(duration=num_frames / fps, fps=fps)
            + " "
            + COSMOS3_DEFAULT_RESOLUTION_TEMPLATE.format(height=height, width=width)
        )
    if emphasize:
        formatted += CONTROL_DIRECTIVE_TEMPLATE.format(hints=hint)
    return formatted


def validate_transfer_control(value: object) -> None:
    """Only precomputed, unit-weight controls are supported by Sim-Transfer."""
    if value is None or value is False:
        return
    if value is True:
        raise ValueError(
            "Sim-Transfer requires precomputed control bytes; automatic extraction is unsupported"
        )
    if isinstance(value, dict):
        unknown = set(value) - {"control", "control_weight"}
        if unknown:
            raise ValueError(f"Unsupported precomputed-control options: {sorted(unknown)}")
        if value.get("control_weight", 1.0) != 1.0:
            raise ValueError("Sim-Transfer single-control weight must equal 1.0")
    _validate_precomputed_control_hint(value)


def control_video_info(data: bytes) -> tuple[int, int, float]:
    """Read width, height and frame rate from the control stream header."""
    import av

    with av.open(BytesIO(data)) as container:
        if not container.streams.video:
            raise ValueError("Control media contains no video stream")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        if rate is None or not math.isfinite(float(rate)) or float(rate) <= 0.5:
            raise ValueError("Control video must declare an FPS greater than 0.5")
        validate_control_budget(stream.width, stream.height, 1, 1, 1)
        return stream.width, stream.height, float(rate)


def resolve_control_size(
    source_width: int, source_height: int, height: int | None, width: int | None
) -> tuple[int, int]:
    """Choose a 480-tier, patch-aligned size without stretching the control geometry."""
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Control video must declare positive dimensions")
    if (height is None) != (width is None):
        raise ValueError("Specify both height and width, or omit both")
    ratio = source_width / source_height
    if height is None:
        width, height = find_closest_target_size(source_height, source_width, 480)
        for short_side in (480, 448, 512, 544):
            if abs((width / height) / ratio - 1) <= 0.03:
                break
            # At 544 pixels, rounding to 32 pixels changes the aspect ratio by less than 3%.
            height = short_side if ratio >= 1 else max(32, round(short_side / ratio / 32) * 32)
            width = max(32, round(height * ratio / 32) * 32)
    if height <= 0 or width <= 0 or height % 32 or width % 32:
        raise ValueError("Sim-Transfer dimensions must be positive multiples of 32")
    if abs((width / height) / ratio - 1) > 0.03:
        raise ValueError("Requested dimensions distort the control aspect ratio by more than 3%")
    return height, width


def decode_control(
    data: bytes, hint: str, height: int, width: int, num_frames: int
) -> torch.Tensor:
    """Decode and resize the requested control frames without cropping.

    Args:
        data: Encoded control-video bytes.
        hint: Control type. Segmentation uses nearest-neighbor resizing; other controls use bilinear resizing.
        height: Output height in pixels.
        width: Output width in pixels.
        num_frames: Number of frames to decode.

    Returns:
        RGB controls shaped [3, T, H, W] with values in [0, 255].
        Depth uses float32 to preserve fractional resized values. Other controls use uint8.
    """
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
        if not container.streams.video:
            raise ValueError("Control media contains no video stream")
        stream = container.streams.video[0]
        validate_control_budget(stream.width, stream.height, height, width, num_frames)
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != (stream.width, stream.height):
                raise ValueError("Control frame dimensions differ from the stream header")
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
    defaults={"kv_cache_inference_size": None, "attention_sink_size": None},
    doc="Causal Cosmos3 control-video generation with bounded KV history.",
)
class Cosmos3NanoSimTransferPipeline(Cosmos3OmniMoTPipeline):
    transformer: Cosmos3SimTransferTransformer
    supports_control_video = True

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        self._check_serving_config(pipeline_config)
        try:
            import av  # noqa: F401
        except ImportError as exc:
            raise ImportError("Install PyAV (pip install 'av>=16,<20') for Sim-Transfer") from exc
        self.transfer_settings: Cosmos3TransferSettings | None = None
        self.window_frames: int | None = None
        self.sink_frames: int | None = None
        super().__init__(pipeline_config)

    @staticmethod
    def _check_serving_config(config: DiffusionPipelineConfig) -> None:
        """Reject unsupported engine features before allocating model weights."""
        model = config.model_configs["transformer"]
        if config.visual_gen_mapping is not None and config.visual_gen_mapping.world_size != 1:
            raise ValueError("Sim-Transfer currently requires a single GPU")
        if config.cuda_graph.enable or config.torch_compile.enable:
            raise ValueError(
                "Sim-Transfer requires cuda_graph_config.enable=false and torch_compile_config.enable=false"
            )
        schedule = TransformerQuantSchedule.from_config(model)
        if schedule.linear or schedule.attention:
            raise ValueError("Sim-Transfer does not support per-step quantization ignore_steps")
        quant = model.quant_config
        if (
            quant.quant_algo is not None
            or quant.kv_cache_quant_algo is not None
            or model.quant_config_dict
        ):
            raise ValueError("Sim-Transfer supports only unquantized BF16 checkpoints")
        if model.attention.quant_attention_config or model.attention.sparse_attention_config:
            raise ValueError("Sim-Transfer requires dense, unquantized attention")
        if model.cache is not None:
            raise ValueError("Sim-Transfer does not support denoiser cache acceleration")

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
        self.transfer_settings = self.resolver.config().transfer
        if self.transfer_settings is None:
            raise ValueError("Sim-Transfer requires a control_video checkpoint")
        settings = self.transfer_settings
        self.window_frames = self.pipeline_config.extra_attrs.get("kv_cache_inference_size")
        self.sink_frames = self.pipeline_config.extra_attrs.get("attention_sink_size")
        if self.window_frames is None:
            self.window_frames = settings.window_frames
        if self.sink_frames is None:
            self.sink_frames = settings.sink_frames
        TransferHistory(self.window_frames, self.sink_frames, 1)
        logger.info(
            f"Sim-Transfer bounded history: kv_cache_inference_size={self.window_frames}, "
            f"attention_sink_size={self.sink_frames}; export no_eviction={settings.no_eviction} "
            "is not used by this bounded runtime."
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
            for key in (*SIM_TRANSFER_HINTS, "emphasize_control_in_prompt")
        }
        for hint in SIM_TRANSFER_HINTS:
            specs[hint] = specs[hint].model_copy(
                update={
                    "validator": validate_transfer_control,
                    "description": "Precomputed control video as encoded MP4/AVI bytes; weight must be 1.0.",
                }
            )
        specs["emphasize_control_in_prompt"] = specs["emphasize_control_in_prompt"].model_copy(
            update={"default": None}
        )
        specs.update(
            max_sequence_length=ExtraParamSchema(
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
        specified = req.params.model_fields_set
        return self.forward(
            prompt=req.prompt,
            height=req.params.height if "height" in specified else None,
            width=req.params.width if "width" in specified else None,
            num_frames=req.params.num_frames,
            frame_rate=req.params.frame_rate
            if "frame_rate" in specified or "num_frames" in specified
            else None,
            seed=req.params.seed,
            guidance_scale=req.params.guidance_scale,
            num_inference_steps=req.params.num_inference_steps,
            **(req.params.extra_params or {}),
        )

    @CuDNNAttention.request_graph_cache()
    @torch.no_grad()
    def forward(
        self,
        prompt: str | list[str],
        *,
        height: int | None = None,
        width: int | None = None,
        num_frames: int = 121,
        frame_rate: float | None = None,
        seed: int = 42,
        max_sequence_length: int = 4096,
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
        if num_frames < 1:
            raise ValueError("Video frame count must be positive")
        self.sampling.validate_request(num_inference_steps, guidance_scale)
        active = [(k, v) for k, v in controls.items() if v is not None and v is not False]
        if len(active) != 1 or active[0][0] not in SIM_TRANSFER_HINTS:
            raise ValueError(
                "Exactly one precomputed depth, seg, edge, or blur control is required"
            )
        hint, control = active[0]
        validate_transfer_control(control)
        if isinstance(control, dict):
            control = control.get("control")
        if not isinstance(control, bytes):
            raise ValueError("Supply the precomputed control video as encoded bytes")
        source_width, source_height, source_fps = control_video_info(control)
        height, width = resolve_control_size(source_width, source_height, height, width)
        validate_control_budget(source_width, source_height, height, width, num_frames)
        frame_rate = source_fps if frame_rate is None else frame_rate
        if not math.isfinite(frame_rate) or frame_rate <= 0.5:
            raise ValueError("Video FPS must be finite and greater than 0.5")
        settings = self.transfer_settings
        if settings is None or self.window_frames is None or self.sink_frames is None:
            raise RuntimeError("Load the Sim-Transfer checkpoint before inference")
        stride = settings.spatial_stride
        formatted = format_transfer_prompt(
            prompt,
            hint,
            num_frames,
            frame_rate,
            height,
            width,
            settings.emphasize_control_in_prompt
            if emphasize_control_in_prompt is None
            else emphasize_control_in_prompt,
        )
        ids = self._prompt_token_ids(
            formatted, max_sequence_length, True, SYSTEM_PROMPT, truncate=False
        )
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
        history = TransferHistory(
            self.window_frames,
            self.sink_frames,
            (height // stride) * (width // stride),
            max_frames=control_latents.shape[2],
        )
        timer.mark_denoise_start()
        generated = []
        steps = self.sampling.fixed_stochastic_schedule(
            self.scheduler, self.device, SamplingSchedule(grid="fixed", flow_shift=1.0)
        )
        with self.offloader.context_if_requested(COSMOS3_GENERATOR_OFFLOAD_COMPONENT):
            for index in range(control_latents.shape[2]):
                history.trim()
                rope = self.transformer.frame_rope(
                    control_latents[:, :, index : index + 1], text_kv, index, frame_rate
                )
                kwargs = dict(
                    text_kv=text_kv, history=history, frame_index=index, fps=frame_rate, rope=rope
                )
                prediction, kv = self.transformer.forward_frame(
                    control_latents[:, :, index : index + 1], None, clean=True, **kwargs
                )
                history.append(kv)
                del prediction, kv
                generator = make_noise_generator((int(seed) + index) % (2**64), self.device)
                latent = randn_tensor(
                    control_latents[:, :, index : index + 1].shape,
                    generator=generator,
                    device=self.device,
                    dtype=self.dtype,
                ).float()
                for step, timestep in enumerate(steps.timesteps):
                    velocity, noisy_kv = self.transformer.forward_frame(
                        latent.to(self.dtype), timestep.reshape(1), clean=False, **kwargs
                    )
                    assert velocity is not None
                    latent = steps.step(step, velocity.float(), latent, generator)
                    del velocity, noisy_kv
                latent = latent.to(self.dtype)
                generated.append(latent)
                if index + 1 < control_latents.shape[2]:
                    prediction, kv = self.transformer.forward_frame(
                        latent, None, clean=True, **kwargs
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
