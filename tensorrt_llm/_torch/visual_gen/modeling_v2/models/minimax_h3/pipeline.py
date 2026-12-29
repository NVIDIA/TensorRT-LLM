# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.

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

"""TRT-LLM VisualGen pipeline for MiniMax-H3 FL2VA and Ref2VA checkpoints."""

import base64
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional
from urllib.parse import unquote, urlparse

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3Audio, MiniMaxH3Scheduler
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image, ImageOps
from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from tensorrt_llm._torch.visual_gen.cache.seacache import SeaCacheController
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import (
    BasePipeline,
    ExtraParamSchema,
    RefSlotSpec,
    RoleSpec,
)
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm.inputs.utils import convert_image_mode, load_image
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import SeaCacheConfig, VCQuantAttentionConfig

from .components.attention_adapters import H3StepContext, resolve_h3_attention_cls
from .components.attention_adapters.runtime import H3AttentionRuntime
from .components.text_encoder import encode_text_tokens
from .components.tiled_vae import TiledAutoencoderKLMiniMaxH3
from .components.ulysses_peer_write_attention import H3UlyssesPeerWriteExchanges
from .components.vae import (
    _prepare_audio_vae_decoder,
    _prepare_vae_decoder,
    decode_audio,
    decode_video,
)
from .ops.vsa import build_h3_vsa_metadata
from .packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_CANVAS_MULTIPLE,
    MINIMAX_H3_FPS,
    MINIMAX_H3_KEYFRAME_ENCODE_SEED,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    MINIMAX_H3_MAX_DURATION,
    MINIMAX_H3_MAX_PIXELS,
    MINIMAX_H3_MIN_DURATION,
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
    MiniMaxH3PackedSequence,
    align_num_frames,
    audio_latent_num_frames,
    build_packed_sequence,
    build_row_timestep_plan,
    keyframe_condition_noise,
    patchify_video_latents,
    prepare_keyframe_image,
    resolve_canvas_size,
    unpatchify_video_tokens,
    video_latent_num_frames,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.sleep import PipelineSleepManager, SleepRestoreMode


# Media rows have a fixed bound for standard requests. Reserve extra room for prompt
# and vision tokens without making this an input limit.
_CROSS_HOST_CONTEXT_ROWS = 4096


def _cross_host_packed_rows() -> int:
    """Packed row budget for a maximum-size clip and two conditioning keyframes."""
    num_frames = align_num_frames(int(MINIMAX_H3_MAX_DURATION * MINIMAX_H3_FPS))
    rows_per_frame = MINIMAX_H3_MAX_PIXELS // MINIMAX_H3_CANVAS_MULTIPLE**2
    video_rows = (video_latent_num_frames(num_frames) + 2) * rows_per_frame
    audio_rows = audio_latent_num_frames(num_frames) * MINIMAX_H3_AUDIO_CHANNELS
    return video_rows + audio_rows + _CROSS_HOST_CONTEXT_ROWS


def _component_skipped(
    skip_components: list[str | PipelineComponent],
    component: PipelineComponent,
) -> bool:
    return component in skip_components or component.value in skip_components


def _check_denoise_step(velocity: torch.Tensor, name: str, step: int) -> None:
    """Reject a denoising step that cannot produce a usable frame.

    An all-zero or non-finite velocity yields an all-zero latent, which decodes
    to a black frame (and silent audio) without raising anywhere.
    """
    # Reduce both conditions on device and read them back together, so the
    # check costs one sync per call rather than one per condition.
    finite, nonzero = torch.stack([torch.isfinite(velocity).all(), velocity.any()]).tolist()
    if not finite:
        raise RuntimeError(
            f"MiniMax-H3 {name} velocity is not finite at denoising step {step}; "
            "refusing to emit a corrupt result."
        )
    if not nonzero:
        raise RuntimeError(
            f"MiniMax-H3 {name} velocity is all zeros at denoising step {step}; "
            "this decodes to a blank output, so the result is rejected."
        )


def _build_row_timestep_plans(
    layout: MiniMaxH3PackedSequence,
    video_timesteps: torch.Tensor,
    audio_timesteps: torch.Tensor,
    device: torch.device,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Build the row-timestep plan of a request on the host and its copy on ``device``.

    Args:
        layout: Packed sequence of the request.
        video_timesteps: ``[num_steps]`` video schedule in H3 time (1 is clean).
        audio_timesteps: ``[num_steps]`` audio schedule in H3 time.
        device: Device the transformer runs on.

    Returns:
        ``(host_plan, device_plan)``. Entry ``i`` of each is the ``(values, indices)`` pair
        ``build_row_timesteps`` yields for step ``i``: float32 ``[num_values]`` and int64
        ``[sequence_length]``.
    """
    # The schedules live on the device: read each back once instead of once per step.
    video_times = video_timesteps.tolist()
    audio_times = audio_timesteps.tolist()
    host_plan = build_row_timestep_plan(
        layout,
        video_times,
        audio_times,
        [max(video_time, MINIMAX_H3_KEYFRAME_NOISE_AUG) for video_time in video_times],
        1.0,
    )
    # Steps that share a host index tensor share its device copy as well.
    device_indices: dict[int, torch.Tensor] = {}
    device_plan = []
    for values, indices in host_plan:
        indices_device = device_indices.get(id(indices))
        if indices_device is None:
            indices_device = device_indices[id(indices)] = indices.to(device)
        device_plan.append((values.to(device), indices_device))
    return host_plan, device_plan


class H3PipelineBase(BasePipeline):
    """Joint packed-sequence video and stereo-audio generation with MiniMax-H3.

    Args:
        pipeline_config: Internal VisualGen pipeline configuration resolved from
            the checkpoint and ``VisualGenArgs``.
    """

    VIDEO_SCHEDULER_SHIFT = 12.0
    AUDIO_SCHEDULER_SHIFT = 3.0
    derive_output_size_from_reference = True
    _supports_seacache = False
    _seacache_config: SeaCacheConfig | None = None

    @staticmethod
    def _request_generator(seed: int) -> torch.Generator:
        """Create the CPU generator required by the released H3 RNG contract."""
        return torch.Generator().manual_seed(seed)

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        adapter_cls = resolve_h3_attention_cls(pipeline_config.attention)
        if adapter_cls is not None:
            adapter_cls.check_device_support(getattr(pipeline_config, "device", None) or "cuda")
        self._seacache_config = (
            pipeline_config.seacache
            if self._supports_seacache and pipeline_config.cache is not None
            else None
        )
        if pipeline_config.cache is not None and self._seacache_config is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not support "
                f"cache_backend={pipeline_config.cache.cache_backend!r}."
            )
        if pipeline_config.cuda_graph.enable:
            raise NotImplementedError(
                "CUDA graphs are not yet supported for MiniMax-H3's packed layout inputs."
            )
        vgm = getattr(pipeline_config, "visual_gen_mapping", None)
        world_size = vgm.world_size if vgm is not None else pipeline_config.mapping.world_size
        recipe = getattr(pipeline_config.attention, "quant_attention_config", None)
        if self._seacache_config is not None:
            if world_size != 1:
                raise NotImplementedError("MiniMax-H3 SeaCache currently requires one GPU.")
            if pipeline_config.cpu_offload_config.enable:
                raise NotImplementedError("MiniMax-H3 SeaCache requires resident model weights.")
            if getattr(pipeline_config.primary_model_config.quant_config, "ignore_steps", ()):
                raise NotImplementedError(
                    "MiniMax-H3 SeaCache cannot be combined with per-step Linear precision changes."
                )
            if (
                self._seacache_config.max_continuous_cached_steps != 0
                and isinstance(recipe, VCQuantAttentionConfig)
                and recipe.repair_budget == 0
            ):
                raise NotImplementedError(
                    "MiniMax-H3 SeaCache cannot be combined with VC-Attention V grouping "
                    "(repair_budget=0)."
                )
        vae_size = pipeline_config.parallel.parallel_vae_size
        if not 1 <= vae_size <= world_size:
            raise ValueError("MiniMax-H3 parallel_vae_size must be between 1 and world_size.")
        self.audio_vae = None
        self.audio_scheduler = None
        self.processor = None
        self._sleep_manager: Optional["PipelineSleepManager"] = None
        self._sleep_loading: bool = False
        self.attention_runtime = H3AttentionRuntime()
        super().__init__(pipeline_config)

    def _with_ulysses_ce_context(self, config: DiffusionModelConfig) -> DiffusionModelConfig:
        # BasePipeline calls this before it constructs the Transformer.
        self.attention_runtime.ulysses_ce_context = self._ulysses_ce_context
        return config

    def _setup_cache_acceleration(self) -> None:
        # H3's SeaCache hook uses the video latent layout of each request.
        if self._seacache_config is None:
            super()._setup_cache_acceleration()

    def default_offload_stages(self) -> tuple[tuple[str, ...], ...]:
        return (("text_encoder",), ("transformer",), ("vae",), ("audio_vae",))

    def extra_offload_component_names(self) -> set[str]:
        # Non-participating ranks receive embeddings instead of loading Qwen.
        return {PipelineComponent.TEXT_ENCODER.value}

    def offload_pipeline_components(self) -> dict[str, torch.nn.Module]:
        return {
            name: component
            for name in ("text_encoder", "transformer", "vae", "audio_vae")
            if (component := getattr(self, name, None)) is not None
        }

    def _check_sleep_world_size(self) -> None:
        config = self.pipeline_config
        vgm = config.visual_gen_mapping
        if (
            self.mapping.world_size != 1
            or config.parallel.n_workers != 1
            or (vgm is not None and vgm.world_size != 1)
        ):
            raise ValueError("MiniMax-H3 sleep/wake currently requires world_size=1")

    @contextmanager
    def _sleep_loading_context(
        self,
        restore_mode: "SleepRestoreMode",
        *,
        device: torch.device,
        release_host_backup: bool = False,
    ) -> Iterator[None]:
        """Back persistent H3 allocations while keeping warmup outside the pool."""
        config = self.pipeline_config
        self._check_sleep_world_size()
        if config.cpu_offload_config.enable or config.cuda_graph.enable:
            raise ValueError(
                "MiniMax-H3 sleep cannot be combined with CPU offloading or CUDA graphs"
            )
        if config.cache is not None or config.runtime_lora is not None:
            raise ValueError(
                "MiniMax-H3 sleep does not yet support cache acceleration or runtime LoRA"
            )
        if self._sleep_manager is not None:
            raise RuntimeError("Pipeline sleep was already enabled during loading")

        from tensorrt_llm._torch.visual_gen.sleep import PipelineSleepManager

        manager = PipelineSleepManager(
            restore_mode, device, release_host_backup=release_host_backup
        )
        self._sleep_loading = True
        try:
            with manager.loading():
                yield
            self._sleep_manager = manager
        finally:
            self._sleep_loading = False

    def sleep(self) -> None:
        """Reject new generation and wait for the active call before releasing GPU memory."""
        if self._sleep_manager is None:
            raise RuntimeError("Pipeline sleep was not enabled during loading")
        self._check_sleep_world_size()
        self._sleep_manager.sleep(on_drained=self._release_attention_runtimes)

    def wake_up(self) -> None:
        """Restore managed GPU memory before admitting more inference."""
        if self._sleep_manager is None:
            raise RuntimeError("Pipeline sleep was not enabled during loading")
        self._check_sleep_world_size()
        self._sleep_manager.wake_up()

    @property
    def is_sleeping(self) -> bool:
        return self._sleep_manager is not None and self._sleep_manager.is_sleeping

    def setup_parallel_vae(self) -> None:
        """Use the shared VAE group for independent spatial tile decoding."""
        size = self.pipeline_config.parallel.parallel_vae_size
        self._parallel_vae_enabled = size > 1 and self.vae is not None
        if not self._parallel_vae_enabled:
            return
        vgm = self.pipeline_config.visual_gen_mapping
        if vgm is None:
            raise RuntimeError("MiniMax-H3 parallel VAE requires a VisualGen mapping.")
        if self.rank not in vgm.vae_ranks:
            return
        if vgm.vae_group is None:
            raise RuntimeError("MiniMax-H3 parallel VAE requires a VAE group.")
        if torch.distributed.get_world_size(vgm.vae_group) != size:
            raise RuntimeError("MiniMax-H3 VAE group size does not match parallel_vae_size.")
        self.vae.configure_parallel(group=vgm.vae_group)
        logger.info(f"MiniMax-H3 spatial VAE tile decode ranks={size}")

    @property
    def default_generation_params(self) -> dict:
        return {
            # MiniMax-H3 derives the default canvas from the first present
            # keyframe, or from 16:9 for T2VA.
            "height": None,
            "width": None,
            "num_frames": 124,
            "frame_rate": float(MINIMAX_H3_FPS),
            "num_inference_steps": 50,
        }

    @property
    def ref_slot_specs(self) -> dict[str, RefSlotSpec]:
        return {
            "image_reference": RefSlotSpec(
                modality="image",
                roles=[
                    RoleSpec(role="first_frame", min=0, max=1),
                    RoleSpec(role="last_frame", min=0, max=1),
                ],
            ),
        }

    @property
    def extra_param_specs(self) -> dict[str, ExtraParamSchema]:
        return {
            "output_type": ExtraParamSchema(
                type="Literal['pt', 'latent']",
                default="pt",
                description="Return decoded media (pt) or float32 final denoising tensors "
                "(latent): video [B, rows, C*p] and audio [B, rows, C], without "
                "conditioning rows or frame/audio rates.",
                tensor_output_values=("latent",),
            ),
        }

    @property
    def default_warmup_resolutions(self) -> list[tuple[int, int]]:
        return [(768, 1344)]

    @property
    def default_warmup_num_frames(self) -> list[int]:
        return [124]

    @property
    def resolution_multiple_of(self) -> tuple[int, int]:
        return (MINIMAX_H3_CANVAS_MULTIPLE, MINIMAX_H3_CANVAS_MULTIPLE)

    def _run_warmup(
        self,
        height: int,
        width: int,
        num_frames: int,
        steps: int,
    ) -> None:
        self.forward(
            prompt="warmup",
            seed=42,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=float(MINIMAX_H3_FPS),
            num_inference_steps=steps,
        )

    def load_weights(self, weights: dict) -> None:
        transformer_weights = weights.get(PipelineComponent.TRANSFORMER, weights)
        self.transformer.load_weights(transformer_weights)
        self.transformer.eval()

    def _load_text_encoder(self, checkpoint_dir, device, offloaded):
        return (
            Qwen3VLForConditionalGeneration.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.TEXT_ENCODER,
                torch_dtype=torch.bfloat16,
            )
            .to("cpu" if "text_encoder" in offloaded else device)
            .eval()
        )

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list[str | PipelineComponent]] = None,
        **kwargs: object,
    ) -> None:
        del kwargs
        skip_components = skip_components or []
        offloaded = self.offloader.requested_components()

        if not _component_skipped(skip_components, PipelineComponent.TOKENIZER):
            self.tokenizer = Qwen2TokenizerFast.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.TOKENIZER,
            )
        if not _component_skipped(skip_components, PipelineComponent.PROCESSOR):
            self.processor = Qwen3VLProcessor.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.PROCESSOR,
            )
        if not _component_skipped(skip_components, PipelineComponent.TEXT_ENCODER):
            self.text_encoder = self._load_text_encoder(checkpoint_dir, device, offloaded)
        if not _component_skipped(skip_components, PipelineComponent.VAE):
            self.vae = TiledAutoencoderKLMiniMaxH3.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.VAE,
                torch_dtype=torch.float32,
            ).to(device)
            self.vae.eval()
        if not _component_skipped(skip_components, PipelineComponent.AUDIO_VAE):
            self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.AUDIO_VAE,
                torch_dtype=torch.float32,
            ).to("cpu" if "audio_vae" in offloaded else device)
            self.audio_vae.eval()
        if not _component_skipped(skip_components, PipelineComponent.SCHEDULER):
            self.scheduler = MiniMaxH3Scheduler.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.SCHEDULER,
            )
        if not _component_skipped(skip_components, PipelineComponent.AUDIO_SCHEDULER):
            self.audio_scheduler = MiniMaxH3Scheduler.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.AUDIO_SCHEDULER,
            )

    def post_load_weights(self) -> None:
        super().post_load_weights()
        # Collective: every rank decides here whether its attention layers use the peer-write
        # Ulysses exchange, once the weights are on the GPU and before the blocks are compiled.
        # wake_up() does not repeat it: sleep needs a single rank, which has no Ulysses exchange.
        for runtime in self._iter_attention_runtimes():
            exchanges = runtime.find_resource(H3UlyssesPeerWriteExchanges)
            if exchanges is not None:
                config = self.transformer.config
                exchanges.prepare(
                    (
                        _cross_host_packed_rows(),
                        config.num_attention_heads,
                        config.attention_head_dim,
                    )
                )
        self._configure_scheduler_shifts()
        if self.vae is not None and self.device.type == "cuda":
            offloaded = (
                self.offloader.requested_components() if hasattr(self, "offloader") else set()
            )
            managed_vae = (
                getattr(self, "_sleep_loading", False)
                or getattr(self, "_sleep_manager", None) is not None
                or "vae" in offloaded
            )
            _prepare_vae_decoder(self.vae, cache_rope=not managed_vae)
        if self.audio_vae is not None:
            removed = _prepare_audio_vae_decoder(self.audio_vae, device=self.device)
            if removed:
                logger.info(
                    f"MiniMax-H3 audio VAE: folded {removed} weight_norm modules into static weights"
                )

    def _configure_scheduler_shifts(self):
        pass

    def _set_timesteps(self, num_inference_steps: int) -> None:
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)
        self.audio_scheduler.set_timesteps(num_inference_steps, device=self.device)

    def torch_compile(self) -> None:
        super().torch_compile()
        # The ViT VAE decoder is 36 identical blocks run once per clip; compile them like the transformer blocks.
        if self.vae is not None:
            tc_config = self.pipeline_config.torch_compile
            blocks = self.vae.decoder.transformer_blocks
            logger.info(
                f"torch.compile: vae.decoder.transformer_blocks ({len(blocks)} blocks, mode=default)"
            )
            self.vae.decoder.transformer_blocks = torch.nn.ModuleList(
                torch.compile(
                    block, mode="default", dynamic=None, fullgraph=tc_config.enable_fullgraph
                )
                for block in blocks
            )

    def _load_request_keyframes(
        self,
        req: Any,
    ) -> tuple[list[Image.Image], tuple[str, ...]]:
        """Load first/last keyframes and preserve their temporal anchors.

        Both keyframe roles are optional, so ``validate_visual_gen_params``
        cannot infer one and requires callers to name it; there is deliberately
        no positional fallback.
        """

        refs = req.params.image_reference or []
        if not isinstance(refs, list):
            refs = [refs]
        if len(refs) > 2:
            raise ValueError(
                "MiniMax-H3 FL2VA accepts at most two images: first frame, then last frame."
            )

        by_role: dict[str, Any] = {}
        for ref in refs:
            role = getattr(ref, "role", None)
            if role not in ("first_frame", "last_frame"):
                raise ValueError(
                    "MiniMax-H3 image_reference requires role 'first_frame' or "
                    f"'last_frame', got {role!r}."
                )
            if role in by_role:
                raise ValueError(f"MiniMax-H3 accepts a single {role} image.")
            by_role[role] = ref.content

        keyframes = []
        keyframe_anchors = []
        for role, anchor in (("first_frame", "first"), ("last_frame", "last")):
            content = by_role.get(role)
            if content is not None:
                if isinstance(content, (bytes, bytearray, memoryview)):
                    with Image.open(BytesIO(bytes(content))) as image:
                        keyframes.append(
                            convert_image_mode(ImageOps.exif_transpose(image), "RGB")
                        )
                elif isinstance(content, Image.Image):
                    keyframes.append(convert_image_mode(ImageOps.exif_transpose(content), "RGB"))
                elif isinstance(content, (str, Path)):
                    raw_uri = str(content)
                    parsed = urlparse(raw_uri)
                    if parsed.scheme in ("", "file"):
                        local_path = Path(
                            unquote(parsed.path) if parsed.scheme == "file" else raw_uri
                        )
                        if local_path.is_file():
                            with Image.open(local_path) as image:
                                keyframes.append(
                                    convert_image_mode(ImageOps.exif_transpose(image), "RGB")
                                )
                        else:
                            keyframes.append(
                                convert_image_mode(
                                    ImageOps.exif_transpose(load_image(raw_uri)), "RGB"
                                )
                            )
                    elif parsed.scheme == "data" and ";base64," in parsed.path:
                        _, encoded = parsed.path.split(";base64,", 1)
                        raw = base64.b64decode(encoded)
                        with Image.open(BytesIO(raw)) as image:
                            keyframes.append(
                                convert_image_mode(ImageOps.exif_transpose(image), "RGB")
                            )
                    elif parsed.scheme in ("http", "https"):
                        keyframes.append(load_image(raw_uri, apply_exif_orientation=True))
                    else:
                        keyframes.append(
                            convert_image_mode(ImageOps.exif_transpose(load_image(raw_uri)), "RGB")
                        )
                else:
                    keyframes.append(
                        convert_image_mode(ImageOps.exif_transpose(load_image(content)), "RGB")
                    )
                keyframe_anchors.append(anchor)
        return keyframes, tuple(keyframe_anchors)

    def prepare_request(self, req: Any) -> None:
        """Resolve mode-dependent canvas geometry before warmup lookup."""

        keyframes, keyframe_anchors = self._load_request_keyframes(req)
        req.prepared_inputs["keyframes"] = keyframes
        req.prepared_inputs["keyframe_anchors"] = keyframe_anchors

        height = req.params.height
        width = req.params.width
        if (height is None) != (width is None):
            raise ValueError("MiniMax-H3 height and width must be set together.")
        if height is None:
            source_width, source_height = keyframes[0].size if keyframes else (16, 9)
            req.params.height, req.params.width = resolve_canvas_size(
                source_width,
                source_height,
            )

    def infer(self, req: Any) -> PipelineOutput:
        if req.params.negative_prompt:
            raise ValueError(
                "MiniMax-H3 is guidance-distilled and does not accept negative_prompt."
            )
        if req.params.num_images_per_prompt != 1:
            raise ValueError("MiniMax-H3 initial support generates one video per request.")

        prompt = req.prompt
        if isinstance(prompt, list):
            if len(prompt) != 1:
                raise ValueError("MiniMax-H3 initial support accepts one prompt per request.")
            prompt = prompt[0]

        output_type = (req.params.extra_params or {}).get("output_type")
        if output_type is None:
            output_type = "pt"
        return self.forward(
            prompt=prompt,
            seed=req.params.seed,
            height=req.params.height,
            width=req.params.width,
            num_frames=req.params.num_frames,
            frame_rate=req.params.frame_rate,
            num_inference_steps=req.params.num_inference_steps,
            output_type=output_type,
            **self._request_conditions(req),
        )

    def _request_conditions(self, req: Any) -> dict:
        prepared_inputs = getattr(req, "prepared_inputs", {})
        keyframes = prepared_inputs.get("keyframes")
        keyframe_anchors = prepared_inputs.get("keyframe_anchors")
        if keyframes is None or keyframe_anchors is None:
            keyframes, keyframe_anchors = self._load_request_keyframes(req)

        return dict(keyframes=keyframes, keyframe_anchors=keyframe_anchors, references=None)

    def _validate_request(
        self,
        prompt: str,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
    ) -> int:
        if not isinstance(prompt, str):
            raise ValueError("MiniMax-H3 accepts one prompt string per request.")
        if frame_rate != MINIMAX_H3_FPS:
            raise ValueError(f"MiniMax-H3 uses a fixed {MINIMAX_H3_FPS} fps, got {frame_rate}.")
        self.validate_resolution(height, width, num_frames)
        aligned_num_frames = align_num_frames(num_frames)
        duration = aligned_num_frames / MINIMAX_H3_FPS
        if not MINIMAX_H3_MIN_DURATION <= duration <= MINIMAX_H3_MAX_DURATION:
            raise ValueError(
                f"MiniMax-H3 duration must be between {MINIMAX_H3_MIN_DURATION} "
                f"and {MINIMAX_H3_MAX_DURATION} seconds after frame alignment; "
                f"got {aligned_num_frames} frames."
            )
        if aligned_num_frames != num_frames:
            logger.warning(
                f"MiniMax-H3 requires 17*n+5 frames; rounding {num_frames} "
                f"up to {aligned_num_frames}."
            )
        return aligned_num_frames

    def _reference_conditioning(
        self, references, prompt, height, width, num_frames, keyframes, generator
    ):
        if references:
            raise ValueError("This MiniMax-H3 target accepts text and first/last keyframes.")
        return None

    def _prepare_keyframes(
        self,
        keyframes: list[Image.Image],
        keyframe_anchors: tuple[str, ...],
        height: int,
        width: int,
    ) -> list[Image.Image]:
        if len(keyframes) != len(keyframe_anchors):
            raise ValueError("Every MiniMax-H3 keyframe must have a matching anchor.")
        if any(anchor not in ("first", "last") for anchor in keyframe_anchors):
            raise ValueError("MiniMax-H3 keyframe anchors must be 'first' or 'last'.")
        prepared = []
        for index, image in enumerate(keyframes):
            # Deliberate deviation: the Diffusers reference does no EXIF
            # handling, so an EXIF-rotated input will not match a golden.
            image = ImageOps.exif_transpose(image).convert("RGB")
            prepared.append(
                prepare_keyframe_image(
                    image,
                    height,
                    width,
                    stretch=index == 0,
                )
            )
        return prepared

    def _encode_prompt(
        self, prompt: str, keyframes: list[Image.Image]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._encode_prompt_local(prompt, keyframes)

    def _encode_prompt_local(
        self,
        prompt: str,
        keyframes: list[Image.Image],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.text_encoder is None:
            raise RuntimeError("MiniMax-H3 text encoder is not loaded on this rank.")

        pixel_values = None
        image_grid_thw = None
        token_ids = []
        token_tags = []
        if keyframes:
            vision = self.processor.image_processor(images=keyframes, return_tensors="pt")
            pixel_values = vision["pixel_values"]
            image_grid_thw = vision["image_grid_thw"]
            merge_size = self.processor.image_processor.merge_size**2
            for index in range(len(keyframes)):
                num_image_tokens = int(image_grid_thw[index].prod()) // merge_size
                label_ids = self.tokenizer(
                    f"<Picture {index + 1}>: ",
                    add_special_tokens=False,
                )["input_ids"]
                vision_ids = [
                    self.tokenizer.convert_tokens_to_ids("<|vision_start|>"),
                    *[
                        self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
                        for _ in range(num_image_tokens)
                    ],
                    self.tokenizer.convert_tokens_to_ids("<|vision_end|>"),
                ]
                token_ids.extend(label_ids + vision_ids)
                token_tags.extend(
                    [MINIMAX_H3_TEXT_TAG] * len(label_ids)
                    + [MINIMAX_H3_VIDEO_TAG] * len(vision_ids)
                )

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        token_ids.extend(prompt_ids)
        token_tags.extend([MINIMAX_H3_TEXT_TAG] * len(prompt_ids))
        vision_inputs = {}
        if pixel_values is not None:
            vision_inputs = {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}
        return self._encode_text_tokens(token_ids, vision_inputs), torch.tensor(
            token_tags, dtype=torch.long
        )

    def _encode_text_tokens(
        self, token_ids: list[int], vision_inputs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Encode one H3 presentation, shared by keyframes and mixed references."""
        return encode_text_tokens(
            self.text_encoder,
            self.processor,
            token_ids,
            vision_inputs,
            device=self.device,
            dtype=self.dtype,
            offloader=self.offloader,
        )

    def _encode_keyframes(
        self,
        keyframes: list[Image.Image],
        latent_height: int,
        latent_width: int,
        generator: torch.Generator,
    ) -> Optional[torch.Tensor]:
        if not keyframes:
            return None

        del latent_height, latent_width
        latents = []
        for image in keyframes:
            pixels = torch.from_numpy(np.array(image)).to(self.device)
            pixels = pixels.permute(2, 0, 1)[None, :, None]
            latents.append(self._encode_visual_condition(pixels))
        return self._prepare_condition_rows(latents, generator)

    def _encode_visual_condition(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode uint8 [1, 3, T, H, W] pixels as normalized FP32 CPU latents."""
        latents_mean = torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        latents_std = torch.tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1)
        pixel_mean = torch.tensor(MINIMAX_H3_PIXEL_MEAN, device=self.device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(MINIMAX_H3_PIXEL_STD, device=self.device).view(1, -1, 1, 1, 1)
        pixels = (pixels.to(torch.float32).div(255.0) - pixel_mean) / pixel_std
        with self.offloader.context_if_requested("vae"):
            posterior = self.vae.encode(pixels).latent_dist
        encode_generator = torch.Generator().manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED)
        latents = posterior.sample(generator=encode_generator).to(torch.float16).float().cpu()
        return (latents - latents_mean) / latents_std

    def _prepare_condition_rows(
        self, latents: list[torch.Tensor], generator: torch.Generator
    ) -> torch.Tensor:
        """Pack and noise heterogeneous visual references in request order."""
        patch_size = self.transformer.config.patch_size
        condition_rows = torch.cat(
            [patchify_video_latents(value, patch_size) for value in latents]
        ).to(self.device)
        noise = keyframe_condition_noise(
            tuple(tuple(value.shape[2:]) for value in latents),
            patch_size,
            self.vae.config.latent_channels,
            generator=generator,
            device=self.device,
        )
        return self.scheduler.scale_noise(condition_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, noise)

    def _prepare_latents(
        self,
        *,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_audio_latents: int,
        generator: torch.Generator,
        condition_latents: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latents = randn_tensor(
            (
                1,
                self.vae.config.latent_channels,
                num_latent_frames,
                latent_height,
                latent_width,
            ),
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )
        video_rows = patchify_video_latents(
            latents,
            self.transformer.config.patch_size,
        )
        if condition_latents is not None:
            video_rows = torch.cat((condition_latents, video_rows))

        audio_rows = randn_tensor(
            (
                num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS,
                self.audio_vae.config.latent_channels,
            ),
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )
        return video_rows, audio_rows

    def _decode_video(
        self,
        rows: torch.Tensor,
        num_condition_rows: int,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
    ) -> torch.Tensor:
        return decode_video(
            self.vae,
            self.offloader,
            self.device,
            self.transformer.config.patch_size,
            rows,
            num_condition_rows,
            num_latent_frames,
            latent_height,
            latent_width,
        )

    def _decode_audio(
        self,
        rows: torch.Tensor,
        num_audio_latents: int,
    ) -> torch.Tensor:
        return decode_audio(self.audio_vae, self.offloader, self.device, rows, num_audio_latents)

    def _get_audio_decode_stream(self, device: torch.device) -> torch.cuda.Stream:
        stream = getattr(self, "_audio_decode_stream", None)
        if stream is None or stream.device != device:
            stream = torch.cuda.Stream(device=device)
            self._audio_decode_stream = stream
        return stream

    def _iter_attention_runtimes(self) -> Iterator[H3AttentionRuntime]:
        seen: set[int] = set()
        runtime = getattr(self, "attention_runtime", None)
        if runtime is not None:
            seen.add(id(runtime))
            yield runtime
        if getattr(self, "transformer", None) is not None:
            for _, model in self.transformer_quant_models():
                model_runtime = getattr(model, "attention_runtime", None)
                if model_runtime is not None and id(model_runtime) not in seen:
                    seen.add(id(model_runtime))
                    yield model_runtime

    def _release_attention_runtimes(self) -> None:
        for runtime in self._iter_attention_runtimes():
            runtime.cleanup()

    def cleanup(self) -> None:
        super().cleanup()
        device = getattr(self, "_device", None)
        if device is not None and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        self._audio_decode_stream = None
        self._release_attention_runtimes()
        pipeline_cfg = getattr(self, "pipeline_config", None)
        vgm = getattr(pipeline_cfg, "visual_gen_mapping", None)
        parallel_cfg = getattr(pipeline_cfg, "parallel", None)
        if (
            vgm is not None
            and vgm.ulysses_size > 1
            and parallel_cfg is not None
            and parallel_cfg.async_ulysses
        ):
            torch.ops.trtllm.ulysses_a2a_async_release(vgm.ulysses_group.boxed())
        vae = getattr(self, "vae", None)
        decoder = getattr(vae, "decoder", None) if vae is not None else None
        if decoder is not None:
            for attr in ("_cached_rope_tables", "_cached_rope_tables_2d"):
                cache = getattr(decoder, attr, None)
                if isinstance(cache, dict):
                    cache.clear()

    def decode_latents(
        self,
        latents: torch.Tensor,
        decode_fn,
        extra_latents=None,
    ):
        """Overlap Audio VAE decoding on a secondary CUDA stream behind Video VAE decoding."""
        if self._parallel_vae_enabled:
            vgm = self.pipeline_config.visual_gen_mapping
            decode_ranks = set(vgm.vae_ranks)
        else:
            decode_ranks = {0}

        if self.rank not in decode_ranks:
            n_results = 1 + (len(extra_latents) if extra_latents else 0)
            return (None,) * n_results if n_results > 1 else None

        offloaded = self.offloader.requested_components() if hasattr(self, "offloader") else set()
        device = getattr(self, "_device", None)
        can_overlap = (
            extra_latents is not None
            and len(extra_latents) == 1
            and "audio" in extra_latents
            and device is not None
            and device.type == "cuda"
            and torch.cuda.is_available()
            and not self._parallel_vae_enabled
            and "vae" not in offloaded
            and "audio_vae" not in offloaded
        )
        if not can_overlap:
            return super().decode_latents(latents, decode_fn, extra_latents)

        audio_latents, audio_fn = extra_latents["audio"]
        primary_stream = torch.cuda.current_stream(device)
        audio_stream = self._get_audio_decode_stream(primary_stream.device)

        denoise_done = torch.cuda.Event()
        denoise_done.record(primary_stream)
        audio_stream.wait_event(denoise_done)
        if isinstance(audio_latents, torch.Tensor) and audio_latents.is_cuda:
            audio_latents.record_stream(audio_stream)

        try:
            with torch.cuda.stream(audio_stream):
                audio_result = audio_fn(audio_latents)
            if isinstance(audio_result, torch.Tensor) and audio_result.is_cuda:
                audio_result.record_stream(primary_stream)
            video_result = decode_fn(latents)
        finally:
            primary_stream.wait_stream(audio_stream)
        return video_result, audio_result

    def _has_attention_ignore_steps(self) -> bool:
        schedule = getattr(self, "_transformer_quant_schedules", {}).get("transformer")
        return bool(schedule is not None and schedule.attention)

    def _is_attention_quant_ignored(self, step_index: int) -> bool:
        schedule = getattr(self, "_transformer_quant_schedules", {}).get("transformer")
        if schedule is None or not schedule.attention:
            return False
        forced = getattr(self, "_forced_quant_ignore_key", None)
        if forced is not None:
            return bool(forced[1])
        return (step_index + getattr(self, "_quant_ignore_step_offset", 0)) in schedule.attention

    @torch.inference_mode()
    def forward(
        self,
        *,
        prompt: str,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        num_inference_steps: int,
        keyframes: Optional[list[Image.Image]] = None,
        keyframe_anchors: Optional[tuple[str, ...]] = None,
        references: Optional[list] = None,
        output_type: Literal["pt", "latent"] = "pt",
    ) -> PipelineOutput:
        # Collective: every rank starts a request here, also after a request that failed. An
        # attention call that the last request abandoned on every rank is closed now, so that
        # request does not cost this one; ranks that cannot be realigned raise here alike.
        for runtime in self._iter_attention_runtimes():
            exchanges = runtime.find_resource(H3UlyssesPeerWriteExchanges)
            if exchanges is not None:
                exchanges.recover()
        manager = getattr(self, "_sleep_manager", None)
        with manager.generation() if manager is not None else nullcontext():
            return self._forward(
                prompt=prompt,
                seed=seed,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=frame_rate,
                num_inference_steps=num_inference_steps,
                keyframes=keyframes,
                keyframe_anchors=keyframe_anchors,
                references=references,
                output_type=output_type,
            )

    def _forward(
        self,
        *,
        prompt: str,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        num_inference_steps: int,
        keyframes: Optional[list[Image.Image]] = None,
        keyframe_anchors: Optional[tuple[str, ...]] = None,
        references: Optional[list] = None,
        output_type: Literal["pt", "latent"] = "pt",
    ) -> PipelineOutput:
        if output_type not in ("pt", "latent"):
            raise ValueError(
                f"MiniMax-H3 output_type must be 'pt' or 'latent', got {output_type!r}."
            )
        pipeline_start = time.time()
        timer = CudaPhaseTimer()
        timer.mark_pre_start()

        keyframes = keyframes or []
        num_frames = self._validate_request(
            prompt,
            height,
            width,
            num_frames,
            frame_rate,
        )
        attention = self.pipeline_config.primary_model_config.attention
        sparse = getattr(attention, "sparse_attention_config", None)
        vsa = (
            getattr(attention, "backend", "VANILLA") in ("CUTEDSL", "TRTLLM")
            and getattr(sparse, "algorithm", None) == "vsa"
        )
        if vsa and (keyframes or references):
            raise ValueError("MiniMax-H3 VSA currently supports text-to-video only.")
        if keyframe_anchors is None:
            keyframe_anchors = ("first", "last")[: len(keyframes)]
        keyframes = self._prepare_keyframes(
            keyframes,
            keyframe_anchors,
            height,
            width,
        )
        generator = self._request_generator(seed)
        num_latent_frames = video_latent_num_frames(num_frames)
        latent_height = height // self.vae.spatial_compression_ratio
        latent_width = width // self.vae.spatial_compression_ratio
        num_audio_latents = audio_latent_num_frames(num_frames)

        conditioning = self._reference_conditioning(
            references, prompt, height, width, num_frames, keyframes, generator
        )
        if conditioning is None:
            audio_condition_latents = None
            prompt_embeds, text_token_tags = self._encode_prompt(prompt, keyframes)
            layout = build_packed_sequence(
                text_token_tags,
                num_latent_frames,
                latent_height,
                latent_width,
                num_audio_latents,
                self.transformer.config.patch_size,
                keyframe_anchors,
            )
            condition_latents = self._encode_keyframes(
                keyframes,
                latent_height,
                latent_width,
                generator,
            )
        else:
            prompt_embeds, layout, condition_latents, audio_condition_latents = conditioning
        position_ids = layout.position_ids.to(self.device)
        token_tags = layout.token_tags.to(self.device)
        video_indices = layout.video_indices.to(self.device)
        audio_indices = layout.audio_indices.to(self.device)
        text_indices = layout.text_indices.to(self.device)

        latents, audio_latents = self._prepare_latents(
            num_latent_frames=num_latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            num_audio_latents=num_audio_latents,
            generator=generator,
            condition_latents=condition_latents,
        )

        self._set_timesteps(num_inference_steps)
        # The denoise loop indexes both schedules with one counter, and
        # set_timesteps collapses float32 duplicates, so unequal lengths would
        # silently truncate a stream instead of failing.
        if len(self.scheduler.timesteps) != len(self.audio_scheduler.timesteps):
            raise RuntimeError(
                "MiniMax-H3 video and audio schedules disagree: "
                f"{len(self.scheduler.timesteps)} vs "
                f"{len(self.audio_scheduler.timesteps)} steps."
            )
        row_timestep_plan_cpu, row_timestep_plan = _build_row_timestep_plans(
            layout,
            self.scheduler.timesteps,
            self.audio_scheduler.timesteps,
            self.device,
        )
        attach_layout_info = getattr(self.transformer, "attach_layout_info", None)
        adaln_plan = None
        prepare_adaln_plan = getattr(self.transformer, "prepare_adaln_plan", None)
        static_contexts: dict[bool, object] | None = None
        static_context: object = None
        layout_attach_kwargs = dict(
            token_tags=token_tags,
            video_indices=video_indices,
            audio_indices=audio_indices,
            text_indices=text_indices,
            cpu_token_tags=layout.token_tags,
            cpu_video_indices=layout.video_indices,
            cpu_audio_indices=layout.audio_indices,
            cpu_text_indices=layout.text_indices,
            num_condition_video_rows=layout.num_condition_video_rows,
            timestep_plan=row_timestep_plan,
            cpu_timestep_plan=row_timestep_plan_cpu,
        )

        def _attach_layout_to_bundle(bundle: object) -> None:
            if attach_layout_info is None or bundle is None:
                return
            variant_map = getattr(bundle, "models", None)
            if isinstance(variant_map, dict):
                for ctx in variant_map.values():
                    if ctx is not None:
                        attach_layout_info(ctx, **layout_attach_kwargs)
            else:
                attach_layout_info(bundle, **layout_attach_kwargs)

        with self.offloader.context_if_requested("transformer"):
            if self._has_attention_ignore_steps():
                static_contexts = {}
                for ignored in (False, True):
                    bundle = self.prepare_transformer_inputs(
                        "prepare_static_context",
                        encoder_hidden_states=prompt_embeds,
                        position_ids=position_ids,
                        step_context=H3StepContext(attention_quant_ignored=ignored),
                    )
                    _attach_layout_to_bundle(bundle)
                    static_contexts[ignored] = bundle
                bundle = None
            else:
                static_context = self.prepare_transformer_inputs(
                    "prepare_static_context",
                    encoder_hidden_states=prompt_embeds,
                    position_ids=position_ids,
                )
                _attach_layout_to_bundle(static_context)
            if prepare_adaln_plan is not None:
                adaln_plan = prepare_adaln_plan(
                    [unique_timesteps for unique_timesteps, _ in row_timestep_plan]
                )
        condition_rows = layout.num_condition_video_rows
        condition_prefix = latents[:condition_rows][None]
        audio_condition_rows = layout.num_condition_audio_rows
        audio_condition_prefix = (
            audio_condition_latents[None]
            if audio_condition_latents is not None
            else audio_latents[None, :0]
        )
        # H3's native time increases toward clean. Attention and graph-phase
        # scheduling use descending normalized noise, protecting both streams.
        attention_timesteps = 1.0 - torch.minimum(
            self.scheduler.timesteps, self.audio_scheduler.timesteps
        )

        vsa_metadata = None
        if vsa:
            patch = self.transformer.config.patch_size
            grid = tuple(
                size // p
                for size, p in zip(
                    (num_latent_frames, latent_height, latent_width), patch, strict=True
                )
            )
            vsa_metadata = build_h3_vsa_metadata(
                (text_indices.numel(), audio_indices.numel(), grid),
                sparse.vsa_sparsity,
                self.device,
            )

        step_check_tensors: list[tuple[int, torch.Tensor]] = []
        num_steps = len(row_timestep_plan)
        sea_cache = None
        sea_sigmas: list[float] = []
        sea_cfg = self._seacache_config
        if (
            sea_cfg is not None
            and sea_cfg.max_continuous_cached_steps != 0
            and not (keyframes or references or sparse)
            and num_latent_frames > 1
        ):
            # H3's scheduler time runs from noise to clean, so the noise
            # fraction used by the SEA filter is the complement of video time.
            sea_sigmas = torch.rsub(self.scheduler.timesteps, 1.0).tolist()
            sea_cache = SeaCacheController(
                threshold=sea_cfg.threshold,
                max_continuous_cached_steps=sea_cfg.max_continuous_cached_steps,
                max_warmup_steps=sea_cfg.max_warmup_steps,
            )
            sea_cache.reset(len(sea_sigmas))

        def forward_fn(
            video_latents: torch.Tensor,
            extra_stream_latents: dict[str, torch.Tensor],
            index: int,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            extra_tensors: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            del timestep, encoder_hidden_states, extra_tensors
            unique_timesteps, timestep_indices = row_timestep_plan[index]
            attn_ignored = self._is_attention_quant_ignored(index)
            step_static_context = self.resolve_transformer_inputs(
                static_contexts[attn_ignored] if static_contexts is not None else static_context
            )
            transformer_kwargs = dict(
                hidden_states=(
                    video_latents
                    if condition_rows == 0
                    else torch.cat((condition_prefix, video_latents), dim=1)
                ),
                audio_hidden_states=(
                    extra_stream_latents["audio"]
                    if audio_condition_rows == 0
                    else torch.cat((audio_condition_prefix, extra_stream_latents["audio"]), dim=1)
                ),
                encoder_hidden_states=None,
                timestep=attention_timesteps[index : index + 1],
                conditioning_timesteps=unique_timesteps,
                timestep_indices=timestep_indices,
                token_tags=token_tags,
                position_ids=None,
                video_indices=video_indices,
                audio_indices=audio_indices,
                text_indices=text_indices,
                return_dict=False,
                static_context=step_static_context,
                step_context=H3StepContext(
                    denoise_step=(index, num_steps),
                    attention_quant_ignored=attn_ignored,
                ),
            )
            if vsa_metadata is not None:
                transformer_kwargs["vsa_metadata"] = vsa_metadata
            if adaln_plan is not None:
                transformer_kwargs["precomputed_adaln"] = adaln_plan[index]
            if sea_cache is not None:
                indicator_latents = unpatchify_video_tokens(
                    video_latents,
                    num_latent_frames,
                    latent_height,
                    latent_width,
                    self.vae.config.latent_channels,
                    self.transformer.config.patch_size,
                )
                transformer_kwargs["stack_cache"] = partial(
                    sea_cache.step, index, sea_sigmas[index], indicator_latents
                )
            video_velocity, audio_velocity = self.transformer(**transformer_kwargs)
            video_gen = (
                video_velocity if condition_rows == 0 else video_velocity[:, condition_rows:]
            )
            audio_gen = (
                audio_velocity
                if audio_condition_rows == 0
                else audio_velocity[:, audio_condition_rows:]
            )
            if self.device.type == "cuda":
                step_check_tensors.append(
                    (
                        index,
                        torch.stack(
                            [
                                torch.isfinite(video_gen).all(),
                                video_gen.any(),
                                torch.isfinite(audio_gen).all(),
                                audio_gen.any(),
                            ]
                        ),
                    )
                )
            else:
                _check_denoise_step(video_gen, "video", index)
                _check_denoise_step(audio_gen, "audio", index)
            return video_gen.float(), {"audio": audio_gen.float()}

        timer.mark_denoise_start()
        try:
            with self.offloader.context_if_requested("transformer"):
                generated_latents, extra_latents = self.denoise(
                    latents=latents[condition_rows:][None],
                    scheduler=self.scheduler,
                    prompt_embeds=prompt_embeds,
                    guidance_scale=1.0,
                    forward_fn=forward_fn,
                    extra_streams={"audio": (audio_latents[None], self.audio_scheduler)},
                    extra_stream_timesteps={"audio": self.audio_scheduler.timesteps},
                )
        finally:
            adaln_plan = None
            static_context = None
            static_contexts = None
            if sea_cache is not None:
                sea_cache.release()
        if sea_cache is not None:
            logger.info(f"MiniMax-H3 SeaCache: {sea_cache.get_stats()}")
        if step_check_tensors:
            check_results = torch.stack([flags for _, flags in step_check_tensors]).tolist()
            for (step_idx, _), (v_fin, v_nz, a_fin, a_nz) in zip(
                step_check_tensors, check_results, strict=True
            ):
                if not v_fin:
                    raise RuntimeError(
                        f"MiniMax-H3 video velocity is not finite at denoising step {step_idx}; "
                        "refusing to emit a corrupt result."
                    )
                if not v_nz:
                    raise RuntimeError(
                        f"MiniMax-H3 video velocity is all zeros at denoising step {step_idx}; "
                        "this decodes to a blank output, so the result is rejected."
                    )
                if not a_fin:
                    raise RuntimeError(
                        f"MiniMax-H3 audio velocity is not finite at denoising step {step_idx}; "
                        "refusing to emit a corrupt result."
                    )
                if not a_nz:
                    raise RuntimeError(
                        f"MiniMax-H3 audio velocity is all zeros at denoising step {step_idx}; "
                        "this decodes to a blank output, so the result is rejected."
                    )
        if output_type == "latent":
            # Keep the batch axis and exclude fixed conditioning rows: these are
            # the final scheduler outputs, before either VAE decoder.
            timer.mark_post_start()
            timer.mark_end()
            return timer.fill(PipelineOutput(video=generated_latents, audio=extra_latents["audio"]))
        latents = (
            generated_latents[0]
            if condition_rows == 0
            else torch.cat((condition_prefix, generated_latents), dim=1)[0]
        )
        audio_latents = extra_latents["audio"][0]
        timer.mark_post_start()
        video, audio = self.decode_latents(
            latents,
            decode_fn=lambda rows: self._decode_video(
                rows,
                layout.num_condition_video_rows,
                num_latent_frames,
                latent_height,
                latent_width,
            ),
            extra_latents={
                "audio": (audio_latents, lambda rows: self._decode_audio(rows, num_audio_latents))
            },
        )
        timer.mark_end()
        logger.info(f"MiniMax-H3 inference completed in {time.time() - pipeline_start:.2f}s")
        return timer.fill(
            PipelineOutput(
                video=video,
                audio=audio,
                frame_rate=float(MINIMAX_H3_FPS),
                audio_sample_rate=int(self.audio_vae.config.sampling_rate),
            )
        )
