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

import os
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from io import BytesIO
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import torch
import torch.distributed as dist
from diffusers import AutoencoderKLMiniMaxH3Audio, MiniMaxH3Scheduler
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image, ImageOps
from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, RefSlotSpec, RoleSpec
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.inputs.utils import load_image
from tensorrt_llm.logger import logger

from ..components.text_encoder import encode_text_tokens
from ..ops.vsa import build_h3_vsa_metadata
from .components.adaln_plan_cache import (
    build_adaln_schedule_key,
    compute_present_segments,
    invalidate_adaln_plan_cache,
)
from .components.tiled_vae import (
    TiledAutoencoderKLMiniMaxH3,
    resolve_vae_post_mode,
    resolve_vae_rank0_gather_mode,
    vae_post_stitch_cute_available,
)
from .components.vae import (
    _prepare_audio_vae_decoder,
    _prepare_vae_decoder,
    cleanup_audio_vae_graphs,
    cleanup_vae_caches,
    decode_audio,
    decode_video,
    defer_audio_vae_clone,
    ensure_audio_vae_graph_captured,
)
from .ops.linear import register_h3_to_out_tunable_tactic
from .ops.sdpa import cleanup_flashinfer_cute_sdpa_caches
from .ops.ulysses_qkv import cleanup_ulysses_p2p_workspaces
from .packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_CANVAS_MULTIPLE,
    MINIMAX_H3_FPS,
    MINIMAX_H3_KEYFRAME_ENCODE_SEED,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    MINIMAX_H3_MAX_DURATION,
    MINIMAX_H3_MIN_DURATION,
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
    align_num_frames,
    audio_latent_num_frames,
    build_packed_sequence,
    build_row_timestep_plan,
    keyframe_condition_noise,
    patchify_video_latents,
    prepare_keyframe_image,
    resolve_canvas_size,
    video_latent_num_frames,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.sleep import PipelineSleepManager, SleepRestoreMode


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


class H3PipelineBase(BasePipeline):
    """Joint packed-sequence video and stereo-audio generation with MiniMax-H3.

    Args:
        pipeline_config: Internal VisualGen pipeline configuration resolved from
            the checkpoint and ``VisualGenArgs``.
    """

    VIDEO_SCHEDULER_SHIFT = 12.0
    AUDIO_SCHEDULER_SHIFT = 3.0
    derive_output_size_from_reference = True

    @staticmethod
    def _request_generator(seed: int) -> torch.Generator:
        """Create the CPU generator required by the released H3 RNG contract."""
        return torch.Generator().manual_seed(seed)

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        if (
            pipeline_config.attention.backend == "TRTLLM"
            and torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
        ):
            raise NotImplementedError(
                "MiniMax-H3 currently restricts TRTLLM attention to SM100 or SM103. "
                "Other architectures need model-specific numerical validation; use VANILLA."
            )
        if pipeline_config.cache is not None:
            raise NotImplementedError(
                "TeaCache and Cache-DiT are not quality-validated for MiniMax-H3."
            )
        if pipeline_config.cuda_graph.enable:
            raise NotImplementedError(
                "CUDA graphs are not yet supported for MiniMax-H3's packed layout inputs."
            )
        recipe = getattr(pipeline_config.attention, "quant_attention_config", None)
        if recipe is not None and (
            getattr(recipe, "ignore", None) or getattr(recipe, "ignore_steps", None)
        ):
            raise NotImplementedError(
                "MiniMax-H3 does not yet support quant_attention_config.ignore or "
                "quant_attention_config.ignore_steps."
            )
        vgm = getattr(pipeline_config, "visual_gen_mapping", None)
        world_size = vgm.world_size if vgm is not None else pipeline_config.mapping.world_size
        vae_size = pipeline_config.parallel.parallel_vae_size
        if not 1 <= vae_size <= world_size:
            raise ValueError("MiniMax-H3 parallel_vae_size must be between 1 and world_size.")
        self.audio_vae = None
        self.audio_scheduler = None
        self.processor = None
        self._sleep_manager: Optional["PipelineSleepManager"] = None
        self._rng_executor: Optional[ThreadPoolExecutor] = None
        self._randn_video_buf: Optional[torch.Tensor] = None
        self._randn_audio_buf: Optional[torch.Tensor] = None
        self._randn_transfer_event: Optional[torch.cuda.Event] = None
        self._h2d_staging_bufs: dict[str, torch.Tensor] = {}
        self._h2d_staging_events: dict[str, torch.cuda.Event] = {}
        self._video_timesteps_cpu: Optional[list[float]] = None
        self._audio_timesteps_cpu: Optional[list[float]] = None
        self._aac_executor: Optional[ThreadPoolExecutor] = None
        self._audio_d2h_stream: Optional[torch.cuda.Stream] = None
        self._audio_d2h_pinned_buf: Optional[torch.Tensor] = None
        self._pending_aac_future: Optional[Future[Any]] = None
        self._pending_aac_route: Optional[str] = None
        self._aac_preencode_spec: Optional[tuple[int, float, int]] = None
        super().__init__(pipeline_config)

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
        with manager.loading():
            yield
        self._sleep_manager = manager

    def sleep(self) -> None:
        """Reject new generation and wait for the active call before releasing GPU memory."""
        if self._sleep_manager is None:
            raise RuntimeError("Pipeline sleep was not enabled during loading")
        self._check_sleep_world_size()
        if self.vae is not None and hasattr(self.vae, "cleanup"):
            self.vae.cleanup()
        if self.audio_vae is not None:
            cleanup_audio_vae_graphs(self.audio_vae)
        if getattr(self, "text_encoder", None) is not None and hasattr(
            self.text_encoder, "cleanup"
        ):
            self.text_encoder.cleanup()
        invalidate_adaln_plan_cache(getattr(self, "transformer", None))
        self._release_h2d_staging_buffers()
        self._release_randn_buffers()
        self._sleep_manager.sleep()

    def _release_randn_buffers(self) -> None:
        self._randn_video_buf = None
        self._randn_audio_buf = None
        self._randn_transfer_event = None

    def _release_h2d_staging_buffers(self) -> None:
        bufs = getattr(self, "_h2d_staging_bufs", None)
        if isinstance(bufs, dict):
            bufs.clear()
        events = getattr(self, "_h2d_staging_events", None)
        if isinstance(events, dict):
            events.clear()

    def _to_device_nonblocking(
        self,
        tensor: torch.Tensor,
        slot: str,
        *,
        force_pinned_stage: bool = False,
    ) -> torch.Tensor:
        """Copy a CPU tensor to ``self.device`` via persistent pinned staging when requested."""
        if (
            self.device.type != "cuda"
            or not torch.cuda.is_available()
            or tensor.device == self.device
        ):
            return tensor.to(self.device)
        if tensor.numel() == 0:
            return torch.empty(tensor.shape, dtype=tensor.dtype, device=self.device)
        if tensor.is_pinned():
            return tensor.to(self.device, non_blocking=True)
        if not force_pinned_stage and os.environ.get(
            "H3_PINNED_H2D_STAGING", "0"
        ).strip().lower() not in ("1", "true", "yes", "on"):
            return tensor.to(self.device)
        bufs = getattr(self, "_h2d_staging_bufs", None)
        if bufs is None:
            bufs = {}
            self._h2d_staging_bufs = bufs
        events = getattr(self, "_h2d_staging_events", None)
        if events is None:
            events = {}
            self._h2d_staging_events = events
        prev_ev = events.pop(slot, None)
        if prev_ev is not None and not prev_ev.query():
            prev_ev.synchronize()
        numel = int(tensor.numel())
        with torch.inference_mode(False):
            buf = bufs.get(slot)
            if (
                buf is None
                or buf.dtype != tensor.dtype
                or buf.numel() < numel
                or not buf.is_pinned()
            ):
                buf = torch.empty(numel, dtype=tensor.dtype, pin_memory=prefer_pinned())
                bufs[slot] = buf
            pinned_view = buf[:numel].view(tensor.shape)
            pinned_view.copy_(tensor)
        out = pinned_view.to(self.device, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.device))
        events[slot] = ev
        return out

    def _get_rng_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_rng_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-rng")
            self._rng_executor = executor
        return executor

    @staticmethod
    def _audio_first_aac_overlap_enabled() -> bool:
        return os.environ.get("TRTLLM_H3_AUDIO_FIRST_AAC_OVERLAP", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def _resolve_audio_first_aac_route(
        self,
        *,
        audio_owner_group_rank: int,
        rank0_only_out: bool,
        aac_spec: Optional[tuple[int, float, int]],
    ) -> Optional[str]:
        """Return the active rank-0 audio-first AAC pre-encode route, or None when disabled."""
        if (
            audio_owner_group_rank != 0
            or not rank0_only_out
            or aac_spec is None
            or not self._audio_first_aac_overlap_enabled()
            or not PipelineOutput.preencoded_audio_aac_enabled()
        ):
            return None
        if resolve_vae_post_mode() == "p2p_fused" and vae_post_stitch_cute_available():
            return "p2p_fused"
        if resolve_vae_rank0_gather_mode() == "p2p":
            return "rank0_p2p"
        return None

    def _get_aac_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_aac_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-aac")
            self._aac_executor = executor
        return executor

    @staticmethod
    def _same_cuda_device(a: torch.device | None, b: torch.device | None) -> bool:
        if a is None or b is None:
            return a == b
        if a.type != b.type:
            return False
        if a.type != "cuda":
            return a == b
        idx_a = a.index if a.index is not None else torch.cuda.current_device()
        idx_b = b.index if b.index is not None else torch.cuda.current_device()
        return int(idx_a) == int(idx_b)

    def _get_audio_d2h_stream(self) -> torch.cuda.Stream:
        stream = getattr(self, "_audio_d2h_stream", None)
        if stream is None or not self._same_cuda_device(stream.device, self.device):
            stream = torch.cuda.Stream(device=self.device, priority=-1)
            self._audio_d2h_stream = stream
        return stream

    def _get_audio_d2h_pinned_buf(self, shape: torch.Size, dtype: torch.dtype) -> torch.Tensor:
        buf = getattr(self, "_audio_d2h_pinned_buf", None)
        numel = 1
        for dim in shape:
            numel *= int(dim)
        if buf is None or buf.dtype != dtype or buf.numel() < numel:
            with torch.inference_mode(False):
                buf = torch.empty(numel, dtype=dtype, pin_memory=prefer_pinned())
            self._audio_d2h_pinned_buf = buf
        return buf[:numel].view(shape)

    def _collect_pending_aac_future(self) -> Any:
        fut = getattr(self, "_pending_aac_future", None)
        route = getattr(self, "_pending_aac_route", None)
        self._pending_aac_future = None
        self._pending_aac_route = None
        if fut is None:
            return None
        was_done = fut.done()
        t0 = time.perf_counter()
        try:
            res = fut.result()
        except Exception as exc:
            logger.debug(f"MiniMax-H3 overlapped AAC pre-encode failed cleanly: {exc}")
            return None
        wait_ms = (time.perf_counter() - t0) * 1000.0
        if res is not None:
            logger.info(
                f"MiniMax-H3 overlapped AAC pre-encode ready: "
                f"route={route} already_done={was_done} wait_ms={wait_ms:.2f} "
                f"bytes={len(res.m4a_bytes)}"
            )
        return res

    def cleanup(self) -> None:
        """Release H3 private VAE/text-encoder CUDA graphs, caches, and RNG resources."""
        if self.vae is not None:
            if hasattr(self.vae, "cleanup"):
                self.vae.cleanup()
            cleanup_vae_caches(self.vae)
        if self.audio_vae is not None:
            cleanup_audio_vae_graphs(self.audio_vae)
            cleanup_vae_caches(self.audio_vae)
        if getattr(self, "text_encoder", None) is not None:
            if hasattr(self.text_encoder, "release_multimem"):
                self.text_encoder.release_multimem()
            elif hasattr(self.text_encoder, "cleanup"):
                self.text_encoder.cleanup()
        invalidate_adaln_plan_cache(getattr(self, "transformer", None))
        self._release_h2d_staging_buffers()
        self._release_randn_buffers()
        executor = getattr(self, "_rng_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)
            self._rng_executor = None
        self._collect_pending_aac_future()
        aac_executor = getattr(self, "_aac_executor", None)
        if aac_executor is not None:
            aac_executor.shutdown(wait=True)
            self._aac_executor = None
        self._audio_d2h_stream = None
        self._audio_d2h_pinned_buf = None
        self._aac_preencode_spec = None
        cleanup_ulysses_p2p_workspaces()
        cleanup_flashinfer_cute_sdpa_caches()
        self._audio_decode_stream = None
        super().cleanup()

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
        self._configure_scheduler_shifts()
        if self.vae is not None and self.device.type == "cuda":
            _prepare_vae_decoder(self.vae)
        if self.audio_vae is not None:
            removed = _prepare_audio_vae_decoder(self.audio_vae)
            if removed:
                logger.info(
                    f"MiniMax-H3 audio VAE: folded {removed} weight_norm modules into static weights"
                )

    def _configure_scheduler_shifts(self):
        pass

    def _coalesce_pre_h2d_enabled(self) -> bool:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return False
        if os.environ.get("H3_PINNED_H2D_STAGING", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return False
        return os.environ.get("H3_COALESCE_PRE_H2D", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def _pre_pinned_coalesced_h2d_enabled(self) -> bool:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return False
        return os.environ.get("H3_PRE_PINNED_COALESCED_H2D", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def _set_timesteps_cpu(self, num_inference_steps: int) -> None:
        self.scheduler.set_timesteps(num_inference_steps, device="cpu")
        self.audio_scheduler.set_timesteps(num_inference_steps, device="cpu")
        self._video_timesteps_cpu = self.scheduler.timesteps.tolist()
        self._audio_timesteps_cpu = self.audio_scheduler.timesteps.tolist()

    def _collect_scheduler_h2d_entries(
        self,
    ) -> list[tuple[Any, str, str, torch.Tensor]]:
        entries: list[tuple[Any, str, str, torch.Tensor]] = []
        if hasattr(self.scheduler, "sigmas") and isinstance(self.scheduler.sigmas, torch.Tensor):
            entries.append((self.scheduler, "sigmas", "video_sigmas", self.scheduler.sigmas))
        entries.append((self.scheduler, "timesteps", "video_timesteps", self.scheduler.timesteps))
        if hasattr(self.audio_scheduler, "sigmas") and isinstance(
            self.audio_scheduler.sigmas, torch.Tensor
        ):
            entries.append(
                (self.audio_scheduler, "sigmas", "audio_sigmas", self.audio_scheduler.sigmas)
            )
        entries.append(
            (
                self.audio_scheduler,
                "timesteps",
                "audio_timesteps",
                self.audio_scheduler.timesteps,
            )
        )
        return entries

    def _move_timesteps_to_device(self) -> None:
        if self.device.type == "cpu":
            return
        entries = self._collect_scheduler_h2d_entries()
        if (
            self._coalesce_pre_h2d_enabled()
            and len(entries) > 1
            and all(
                t.device.type == "cpu"
                and t.ndim == 1
                and t.numel() > 0
                and not t.is_pinned()
                and t.dtype == entries[0][3].dtype
                for _, _, _, t in entries
            )
        ):
            sizes = [int(t.numel()) for _, _, _, t in entries]
            packed_cpu = torch.cat([t for _, _, _, t in entries], dim=0)
            packed_dev = (
                self._to_device_nonblocking(packed_cpu, "packed_sched", force_pinned_stage=True)
                if self._pre_pinned_coalesced_h2d_enabled()
                else packed_cpu.to(self.device)
            )
            for (owner, attr, _slot, _t), dev_slice in zip(
                entries, packed_dev.split(sizes), strict=True
            ):
                setattr(owner, attr, dev_slice)
            return
        for owner, attr, slot, tensor in entries:
            setattr(owner, attr, self._to_device_nonblocking(tensor, slot))

    @staticmethod
    def _pre_overlap_layout_prep_enabled() -> bool:
        return os.environ.get("H3_PRE_OVERLAP_LAYOUT_PREP", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def _prepack_layout_and_timesteps_cpu(
        self,
        layout: Any,
        *,
        move_timesteps: bool,
    ) -> tuple[
        Optional[torch.Tensor],
        Optional[list[int]],
        list[tuple[Any, str, str, torch.Tensor]],
        Optional[torch.Tensor],
        Optional[list[int]],
    ]:
        """Pure-CPU prepacking for coalesced layout + scheduler H2D transfers (zero CUDA calls)."""
        coalesce = self._coalesce_pre_h2d_enabled()
        i64_tensors = (
            layout.token_tags,
            layout.video_indices,
            layout.audio_indices,
            layout.text_indices,
        )
        packed_i64_cpu: Optional[torch.Tensor] = None
        i64_sizes: Optional[list[int]] = None
        if coalesce and all(
            t.device.type == "cpu"
            and t.ndim == 1
            and not t.is_pinned()
            and t.dtype == i64_tensors[0].dtype
            for t in i64_tensors
        ):
            i64_sizes = [int(t.numel()) for t in i64_tensors]
            if sum(i64_sizes) > 0:
                packed_i64_cpu = torch.cat(i64_tensors, dim=0)

        sched_entries: list[tuple[Any, str, str, torch.Tensor]] = []
        packed_sched_cpu: Optional[torch.Tensor] = None
        sched_sizes: Optional[list[int]] = None
        if move_timesteps and self.device.type != "cpu":
            sched_entries = self._collect_scheduler_h2d_entries()
            if (
                coalesce
                and len(sched_entries) > 1
                and all(
                    t.device.type == "cpu"
                    and t.ndim == 1
                    and t.numel() > 0
                    and not t.is_pinned()
                    and t.dtype == sched_entries[0][3].dtype
                    for _, _, _, t in sched_entries
                )
            ):
                sched_sizes = [int(t.numel()) for _, _, _, t in sched_entries]
                packed_sched_cpu = torch.cat([t for _, _, _, t in sched_entries], dim=0)

        return packed_i64_cpu, i64_sizes, sched_entries, packed_sched_cpu, sched_sizes

    def _move_layout_and_timesteps_to_device(
        self,
        layout: Any,
        *,
        move_timesteps: bool,
        prepacked: Optional[
            tuple[
                Optional[torch.Tensor],
                Optional[list[int]],
                list[tuple[Any, str, str, torch.Tensor]],
                Optional[torch.Tensor],
                Optional[list[int]],
            ]
        ] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Transfer layout (and optionally scheduler) tensors with minimal pageable H2D syncs.

        Prepares concatenated CPU buffers *before* the first pageable ``.to(self.device)`` so
        host packing overlaps behind the still-running TE4 + early-launched refiner GPU stream,
        reducing 9 pageable H2D syncs to 3 (1 float64 ``position_ids`` + 1 int64 layout pack +
        1 float32 scheduler pack).
        """
        if prepacked is not None:
            packed_i64_cpu, i64_sizes, sched_entries, packed_sched_cpu, sched_sizes = prepacked
        else:
            (
                packed_i64_cpu,
                i64_sizes,
                sched_entries,
                packed_sched_cpu,
                sched_sizes,
            ) = self._prepack_layout_and_timesteps_cpu(layout, move_timesteps=move_timesteps)

        use_pinned_coalesced = self._pre_pinned_coalesced_h2d_enabled()
        position_ids = self._to_device_nonblocking(
            layout.position_ids,
            "position_ids",
            force_pinned_stage=use_pinned_coalesced,
        )
        if packed_i64_cpu is not None and i64_sizes is not None:
            packed_i64_dev = (
                self._to_device_nonblocking(
                    packed_i64_cpu,
                    "packed_i64",
                    force_pinned_stage=True,
                )
                if use_pinned_coalesced
                else packed_i64_cpu.to(self.device)
            )
            token_tags, video_indices, audio_indices, text_indices = packed_i64_dev.split(i64_sizes)
        else:
            token_tags = self._to_device_nonblocking(
                layout.token_tags, "token_tags", force_pinned_stage=use_pinned_coalesced
            )
            video_indices = self._to_device_nonblocking(
                layout.video_indices, "video_indices", force_pinned_stage=use_pinned_coalesced
            )
            audio_indices = self._to_device_nonblocking(
                layout.audio_indices, "audio_indices", force_pinned_stage=use_pinned_coalesced
            )
            text_indices = self._to_device_nonblocking(
                layout.text_indices, "text_indices", force_pinned_stage=use_pinned_coalesced
            )

        if move_timesteps and self.device.type != "cpu":
            if packed_sched_cpu is not None and sched_sizes is not None:
                packed_sched_dev = (
                    self._to_device_nonblocking(
                        packed_sched_cpu,
                        "packed_sched",
                        force_pinned_stage=True,
                    )
                    if use_pinned_coalesced
                    else packed_sched_cpu.to(self.device)
                )
                for (owner, attr, _slot, _t), dev_slice in zip(
                    sched_entries, packed_sched_dev.split(sched_sizes), strict=True
                ):
                    setattr(owner, attr, dev_slice)
            else:
                for owner, attr, slot, tensor in sched_entries:
                    setattr(
                        owner,
                        attr,
                        self._to_device_nonblocking(
                            tensor, slot, force_pinned_stage=use_pinned_coalesced
                        ),
                    )

        return position_ids, token_tags, video_indices, audio_indices, text_indices

    def _set_timesteps(self, num_inference_steps: int) -> None:
        self._set_timesteps_cpu(num_inference_steps)
        self._move_timesteps_to_device()

    def torch_compile(self) -> None:
        super().torch_compile()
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
                        keyframes.append(image.convert("RGB"))
                else:
                    keyframes.append(load_image(content))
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

        return self.forward(
            prompt=prompt,
            seed=req.params.seed,
            height=req.params.height,
            width=req.params.width,
            num_frames=req.params.num_frames,
            frame_rate=req.params.frame_rate,
            num_inference_steps=req.params.num_inference_steps,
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

    def _acquire_cpu_randn_buffers(
        self,
        video_shape: tuple[int, ...],
        audio_shape: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Allocate non-inference host buffers so the worker thread can write in-place
        # via out= regardless of thread-local torch.inference_mode() state.
        use_pinned = self.device.type == "cuda" and torch.cuda.is_available()
        with torch.inference_mode(False):
            if use_pinned:
                prev_event = getattr(self, "_randn_transfer_event", None)
                if prev_event is not None:
                    prev_event.synchronize()
                    self._randn_transfer_event = None
                v_buf = getattr(self, "_randn_video_buf", None)
                if v_buf is None or tuple(v_buf.shape) != video_shape or not v_buf.is_pinned():
                    v_buf = torch.empty(
                        video_shape, dtype=torch.float32, pin_memory=prefer_pinned()
                    )
                    self._randn_video_buf = v_buf
                a_buf = getattr(self, "_randn_audio_buf", None)
                if a_buf is None or tuple(a_buf.shape) != audio_shape or not a_buf.is_pinned():
                    a_buf = torch.empty(
                        audio_shape, dtype=torch.float32, pin_memory=prefer_pinned()
                    )
                    self._randn_audio_buf = a_buf
                return v_buf, a_buf
            return (
                torch.empty(video_shape, dtype=torch.float32),
                torch.empty(audio_shape, dtype=torch.float32),
            )

    @staticmethod
    @torch.no_grad()
    def _fill_cpu_latents(
        video_buf: torch.Tensor,
        audio_buf: torch.Tensor,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Bit-exact CPU torch.Generator draw order matching _prepare_latents.
        torch.randn(video_buf.shape, generator=generator, out=video_buf)
        torch.randn(audio_buf.shape, generator=generator, out=audio_buf)
        return video_buf, audio_buf

    def _launch_async_cpu_latents(
        self,
        *,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_audio_latents: int,
        generator: torch.Generator,
    ) -> Future[tuple[torch.Tensor, torch.Tensor]]:
        video_shape = (
            1,
            self.vae.config.latent_channels,
            num_latent_frames,
            latent_height,
            latent_width,
        )
        audio_shape = (
            num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS,
            self.audio_vae.config.latent_channels,
        )
        video_buf, audio_buf = self._acquire_cpu_randn_buffers(video_shape, audio_shape)
        return self._get_rng_executor().submit(
            self._fill_cpu_latents, video_buf, audio_buf, generator
        )

    def _finish_async_cpu_latents(
        self,
        future: Future[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_cpu, audio_cpu = future.result()
        non_blocking = self.device.type == "cuda" and video_cpu.is_pinned()
        video_gpu = video_cpu.to(self.device, non_blocking=non_blocking)
        audio_rows = audio_cpu.to(self.device, non_blocking=non_blocking)
        if non_blocking:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self._randn_transfer_event = ev
        video_rows = patchify_video_latents(
            video_gpu,
            self.transformer.config.patch_size,
        )
        return video_rows, audio_rows

    @staticmethod
    def _bcast_cpu_latents_enabled() -> bool:
        return os.environ.get("H3_BCAST_CPU_LATENTS", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def _resolve_latent_bcast_group(self) -> tuple[Any, int, int] | None:
        """Return ``(group, group_rank, src_global_rank)`` when SP world_size > 1 on CUDA."""
        if (
            self.device.type != "cuda"
            or not torch.cuda.is_available()
            or not dist.is_available()
            or not dist.is_initialized()
        ):
            return None
        sharder = (
            getattr(self.transformer, "sharder", None) if self.transformer is not None else None
        )
        if (
            sharder is not None
            and int(getattr(sharder, "size", 1)) > 1
            and getattr(sharder, "group", None) is not None
        ):
            grp = sharder.group
            return grp, int(sharder.rank), int(dist.get_global_rank(grp, 0))
        if dist.get_world_size() > 1:
            return None, int(dist.get_rank()), 0
        return None

    def _finish_and_bcast_cpu_latents(
        self,
        future: Optional[Future[tuple[torch.Tensor, torch.Tensor]]],
        *,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_audio_latents: int,
        bcast_group: Any,
        bcast_group_rank: int,
        bcast_src_global_rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy Rank-0 async CPU latents to GPU and NVLink-broadcast bit-identically to all SP ranks."""
        v_ch = int(self.vae.config.latent_channels)
        a_ch = int(self.audio_vae.config.latent_channels)
        video_shape = (1, v_ch, int(num_latent_frames), int(latent_height), int(latent_width))
        audio_shape = (int(num_audio_latents) * MINIMAX_H3_AUDIO_CHANNELS, a_ch)
        v_numel = v_ch * int(num_latent_frames) * int(latent_height) * int(latent_width)
        a_numel = int(num_audio_latents) * MINIMAX_H3_AUDIO_CHANNELS * a_ch

        packed = torch.empty(v_numel + a_numel, dtype=torch.float32, device=self.device)
        if bcast_group_rank == 0:
            assert future is not None
            video_cpu, audio_cpu = future.result()
            non_blocking = self.device.type == "cuda" and video_cpu.is_pinned()
            packed[:v_numel].copy_(video_cpu.reshape(-1), non_blocking=non_blocking)
            packed[v_numel:].copy_(audio_cpu.reshape(-1), non_blocking=non_blocking)
            if non_blocking:
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(self.device))
                self._randn_transfer_event = ev

        dist.broadcast(packed, src=bcast_src_global_rank, group=bcast_group)
        video_gpu = packed[:v_numel].view(video_shape)
        audio_rows = packed[v_numel:].view(audio_shape).clone()
        video_rows = patchify_video_latents(
            video_gpu,
            self.transformer.config.patch_size,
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

    def _get_audio_decode_stream(self) -> torch.cuda.Stream:
        stream = getattr(self, "_audio_decode_stream", None)
        if stream is None or not self._same_cuda_device(stream.device, self.device):
            stream = torch.cuda.Stream(device=self.device, priority=-1)
            self._audio_decode_stream = stream
        return stream

    def decode_latents(
        self,
        latents: torch.Tensor,
        decode_fn,
        extra_latents=None,
    ):
        """Overlap Audio VAE decoding cleanly behind Video VAE decoding.

        Under ``parallel_vae_size >= 4`` (e.g. ``VAE8``), uses asymmetric tile scheduling
        (``7x25 + 1x21 = 196`` tiles): Rank 0 runs body-wave Video VAE only and executes the
        CUDA-graphed Audio VAE on ``audio_stream`` gated on ``wave0_done`` during Ranks 1..7's
        tail wave (zero Video/Audio SM contention on all 8 GPUs, zero cross-stream cudaMalloc),
        then broadcasts the tiny ~1.3 MB stereo waveform across ``vae_group``.
        """
        vgm = self.pipeline_config.visual_gen_mapping if self._parallel_vae_enabled else None
        if self._parallel_vae_enabled:
            decode_ranks = set(vgm.vae_ranks)
        else:
            decode_ranks = {0}

        if self.rank not in decode_ranks:
            n_results = 1 + (len(extra_latents) if extra_latents else 0)
            return (None,) * n_results if n_results > 1 else None

        offloaded = self.offloader.requested_components() if hasattr(self, "offloader") else set()
        can_overlap = (
            extra_latents is not None
            and len(extra_latents) == 1
            and "audio" in extra_latents
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and "vae" not in offloaded
            and "audio_vae" not in offloaded
        )
        if not can_overlap:
            return super().decode_latents(latents, decode_fn, extra_latents)

        audio_latents, audio_fn = extra_latents["audio"]
        primary_stream = torch.cuda.current_stream(self.device)

        can_asym_audio = (
            self._parallel_vae_enabled
            and vgm is not None
            and vgm.vae_group is not None
            and dist.get_world_size(vgm.vae_group) >= 4
            and self.vae is not None
            and self.audio_vae is not None
            and getattr(self.audio_vae, "hop_length", None) is not None
            and isinstance(audio_latents, torch.Tensor)
            and audio_latents.is_cuda
            and audio_latents.ndim == 2
            and audio_latents.shape[0] % MINIMAX_H3_AUDIO_CHANNELS == 0
        )
        if can_asym_audio:
            vae_group = vgm.vae_group
            group_rank = dist.get_rank(vae_group)
            audio_owner_group_rank = (
                self.vae.resolve_audio_owner_rank(vae_group, self.device, default_rank=0)
                if hasattr(self.vae, "resolve_audio_owner_rank")
                else 0
            )
            audio_src_global_rank = dist.get_global_rank(vae_group, audio_owner_group_rank)
            num_audio_latents = int(audio_latents.shape[0]) // MINIMAX_H3_AUDIO_CHANNELS

            wave_done_event = None
            audio_stream = None
            if group_rank == audio_owner_group_rank:
                audio_stream = self._get_audio_decode_stream()
                # Pre-capture Audio VAE CUDA graph once during warmup before async NCCL waves.
                ensure_audio_vae_graph_captured(
                    self.audio_vae,
                    self.device,
                    audio_latents,
                    num_audio_latents,
                    stream=audio_stream,
                )
                wave_done_event = torch.cuda.Event()

            rank0_global = dist.get_global_rank(vae_group, 0)
            rank0_only_out = (
                rank0_global == 0
                and os.environ.get("TRTLLM_H3_VAE_RANK0_ONLY_OUTPUT", "1").strip().lower()
                not in ("0", "false", "no", "off")
                and hasattr(self.vae, "rank0_only_output_context")
            )
            rank0_ctx = (
                self.vae.rank0_only_output_context(True) if rank0_only_out else nullcontext()
            )
            aac_spec = getattr(self, "_aac_preencode_spec", None)
            aac_route = self._resolve_audio_first_aac_route(
                audio_owner_group_rank=audio_owner_group_rank,
                rank0_only_out=rank0_only_out,
                aac_spec=aac_spec,
            )
            if aac_route is not None:
                audio_result_early: torch.Tensor | None = None
                pre_audio_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
                audio_done: torch.cuda.Event | None = None
                audio_concurrent = os.environ.get(
                    "TRTLLM_H3_AUDIO_CONCURRENT_VAE", "1"
                ).strip().lower() not in ("0", "false", "no", "off")
                audio_launched = False
                denoise_done: torch.cuda.Event | None = None
                if group_rank == 0:
                    assert audio_stream is not None
                    self._collect_pending_aac_future()
                    denoise_done = torch.cuda.Event(enable_timing=True)
                    denoise_done.record(primary_stream)

                def _launch_audio_concurrent() -> None:
                    nonlocal audio_launched, audio_result_early, audio_done, pre_audio_events
                    if audio_launched:
                        return
                    audio_launched = True
                    assert audio_stream is not None and denoise_done is not None
                    audio_stream.wait_event(denoise_done)
                    audio_latents.record_stream(audio_stream)
                    with (
                        defer_audio_vae_clone(self.audio_vae),
                        torch.cuda.stream(audio_stream),
                        torch.autocast(device_type="cuda", enabled=False),
                    ):
                        audio_raw = audio_fn(audio_latents)
                        audio_result_early = audio_raw.contiguous().clone()
                    audio_done = torch.cuda.Event(enable_timing=True)
                    audio_done.record(audio_stream)
                    pre_audio_events = (denoise_done, audio_done)
                    if isinstance(audio_result_early, torch.Tensor) and audio_result_early.is_cuda:
                        audio_result_early.record_stream(primary_stream)

                    d2h_stream = self._get_audio_d2h_stream()
                    d2h_stream.wait_event(audio_done)
                    if isinstance(audio_result_early, torch.Tensor) and audio_result_early.is_cuda:
                        audio_result_early.record_stream(d2h_stream)
                    pinned_audio = self._get_audio_d2h_pinned_buf(
                        audio_result_early.shape, audio_result_early.dtype
                    )
                    with torch.cuda.stream(d2h_stream):
                        pinned_audio.copy_(audio_result_early, non_blocking=True)
                    d2h_done = torch.cuda.Event()
                    d2h_done.record(d2h_stream)

                    assert aac_spec is not None
                    num_frames_aac, fps_aac, sr_aac = aac_spec
                    dev_idx = (
                        self.device.index
                        if self.device.index is not None
                        else torch.cuda.current_device()
                    )

                    def _run_preencode() -> Any:
                        torch.cuda.set_device(dev_idx)
                        d2h_done.synchronize()
                        return PipelineOutput.preencode_audio_aac_m4a(
                            pinned_audio,
                            num_frames=num_frames_aac,
                            frame_rate=fps_aac,
                            audio_sample_rate=sr_aac,
                        )

                    self._pending_aac_route = aac_route
                    self._pending_aac_future = self._get_aac_executor().submit(_run_preencode)

                if group_rank == 0 and not audio_concurrent:
                    _launch_audio_concurrent()
                    assert audio_done is not None
                    primary_stream.wait_event(audio_done)

                overlap_ctx_early = (
                    self.vae.audio_overlap_context(
                        audio_owner_group_rank,
                        None,
                        audio_first=not audio_concurrent,
                        audio_concurrent=audio_concurrent,
                        pre_audio_events=None if audio_concurrent else pre_audio_events,
                        audio_launch_cb=(
                            _launch_audio_concurrent
                            if (audio_concurrent and group_rank == 0)
                            else None
                        ),
                    )
                    if hasattr(self.vae, "audio_overlap_context")
                    else nullcontext(None)
                )
                try:
                    with rank0_ctx, overlap_ctx_early:
                        video_result = decode_fn(latents)
                    if audio_concurrent and group_rank == 0 and not audio_launched:
                        _launch_audio_concurrent()
                finally:
                    if audio_concurrent and group_rank == 0 and audio_done is not None:
                        primary_stream.wait_event(audio_done)
                return video_result, audio_result_early

            overlap_ctx = (
                self.vae.audio_overlap_context(audio_owner_group_rank, wave_done_event)
                if hasattr(self.vae, "audio_overlap_context")
                else nullcontext(None)
            )
            with rank0_ctx, overlap_ctx as overlap_state:
                video_result = decode_fn(latents)
            wave_event_recorded = bool(
                overlap_state is not None and overlap_state.wave_event_recorded
            )

            audio_result: torch.Tensor | None
            if group_rank == audio_owner_group_rank:
                assert audio_stream is not None and wave_done_event is not None
                if wave_event_recorded:
                    audio_stream.wait_event(wave_done_event)
                else:
                    fallback_ready = torch.cuda.Event()
                    fallback_ready.record(primary_stream)
                    audio_stream.wait_event(fallback_ready)
                audio_latents.record_stream(audio_stream)

                with (
                    defer_audio_vae_clone(self.audio_vae),
                    torch.cuda.stream(audio_stream),
                    torch.autocast(device_type="cuda", enabled=False),
                ):
                    audio_raw = audio_fn(audio_latents)

                audio_done = torch.cuda.Event()
                audio_done.record(audio_stream)
                if isinstance(audio_raw, torch.Tensor) and audio_raw.is_cuda:
                    audio_raw.record_stream(primary_stream)
                primary_stream.wait_event(audio_done)
                audio_result = audio_raw.contiguous().clone()
            elif rank0_only_out and group_rank != 0:
                audio_result = None
            else:
                num_samples = num_audio_latents * int(self.audio_vae.hop_length)
                audio_result = torch.empty(
                    (1, MINIMAX_H3_AUDIO_CHANNELS, num_samples),
                    dtype=torch.float32,
                    device=self.device,
                )

            if rank0_only_out:
                if audio_owner_group_rank != 0:
                    if group_rank == audio_owner_group_rank:
                        assert audio_result is not None
                        dist.send(audio_result, dst=rank0_global, group=vae_group)
                        audio_result = None
                    elif group_rank == 0:
                        assert audio_result is not None
                        dist.recv(audio_result, src=audio_src_global_rank, group=vae_group)
            else:
                assert audio_result is not None
                dist.broadcast(audio_result, src=audio_src_global_rank, group=vae_group)
            return video_result, audio_result

        audio_stream = self._get_audio_decode_stream()
        denoise_done = torch.cuda.Event()
        denoise_done.record(primary_stream)
        audio_stream.wait_event(denoise_done)
        if isinstance(audio_latents, torch.Tensor) and audio_latents.is_cuda:
            audio_latents.record_stream(audio_stream)

        defer_ctx = (
            defer_audio_vae_clone(self.audio_vae) if self.audio_vae is not None else nullcontext()
        )
        with (
            defer_ctx,
            torch.cuda.stream(audio_stream),
            torch.autocast(device_type="cuda", enabled=False),
        ):
            audio_raw = audio_fn(audio_latents)
        audio_done = torch.cuda.Event()
        audio_done.record(audio_stream)
        if isinstance(audio_raw, torch.Tensor) and audio_raw.is_cuda:
            audio_raw.record_stream(primary_stream)

        try:
            video_result = decode_fn(latents)
        finally:
            primary_stream.wait_event(audio_done)
        audio_result = (
            audio_raw.contiguous().clone()
            if isinstance(audio_raw, torch.Tensor) and audio_raw.is_cuda
            else audio_raw
        )
        return video_result, audio_result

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
    ) -> PipelineOutput:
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
    ) -> PipelineOutput:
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

        # Overlap bit-exact CPU randn_tensor in a background worker thread behind
        # text_encoder, token_refiner, RoPE, and prepare_adaln_plan on T2VA requests
        # (where generator is untouched before _prepare_latents).
        can_async_latents = (
            not references
            and not keyframes
            and getattr(self, "workflow", "fl2va") != "ref2va"
            and type(self)._prepare_latents is H3PipelineBase._prepare_latents
            and isinstance(generator, torch.Generator)
            and generator.device.type == "cpu"
        )
        latent_bcast_info = (
            self._resolve_latent_bcast_group()
            if (can_async_latents and self._bcast_cpu_latents_enabled())
            else None
        )
        use_bcast_cpu_latents = latent_bcast_info is not None
        launch_local_async_latents = can_async_latents and (
            (not use_bcast_cpu_latents) or (latent_bcast_info[1] == 0)
        )
        latents_future: Optional[Future[tuple[torch.Tensor, torch.Tensor]]] = (
            self._launch_async_cpu_latents(
                num_latent_frames=num_latent_frames,
                latent_height=latent_height,
                latent_width=latent_width,
                num_audio_latents=num_audio_latents,
                generator=generator,
            )
            if launch_local_async_latents
            else None
        )
        try:
            conditioning = self._reference_conditioning(
                references, prompt, height, width, num_frames, keyframes, generator
            )
            early_refined_text_embeds: Optional[torch.Tensor] = None
            can_early_refine = (
                os.environ.get("H3_EARLY_REFINER_LAUNCH", "1").strip().lower()
                not in ("0", "false", "no", "off")
                and self.device.type == "cuda"
                and self.transformer is not None
                and hasattr(self.transformer, "prepare_refined_text_embeds")
                and not getattr(self, "_transformer_quant_dispatchers", None)
                and not getattr(self, "_cuda_graph_runners", None)
                and not (
                    getattr(self, "cache_accelerator", None) and self.cache_accelerator.is_enabled()
                )
                and "transformer"
                not in (
                    self.offloader.requested_components() if hasattr(self, "offloader") else set()
                )
            )
            prepacked_h2d = None
            uses_base_timesteps = type(self)._set_timesteps is H3PipelineBase._set_timesteps
            timesteps_prepared_cpu = False
            if conditioning is None:
                audio_condition_latents = None
                prompt_embeds, text_token_tags = self._encode_prompt(prompt, keyframes)
                overlap_layout_prep = (
                    self._pre_overlap_layout_prep_enabled()
                    and can_early_refine
                    and not keyframes
                    and prompt_embeds.is_cuda
                )
                if overlap_layout_prep:
                    layout = build_packed_sequence(
                        text_token_tags,
                        num_latent_frames,
                        latent_height,
                        latent_width,
                        num_audio_latents,
                        self.transformer.config.patch_size,
                        keyframe_anchors,
                    )
                    if uses_base_timesteps:
                        self._set_timesteps_cpu(num_inference_steps)
                        timesteps_prepared_cpu = True
                    prepacked_h2d = self._prepack_layout_and_timesteps_cpu(
                        layout, move_timesteps=uses_base_timesteps
                    )
                    early_refined_text_embeds = self.transformer.prepare_refined_text_embeds(
                        prompt_embeds
                    )
                    condition_latents = self._encode_keyframes(
                        keyframes,
                        latent_height,
                        latent_width,
                        generator,
                    )
                else:
                    if can_early_refine and not keyframes and prompt_embeds.is_cuda:
                        early_refined_text_embeds = self.transformer.prepare_refined_text_embeds(
                            prompt_embeds
                        )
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
            if not timesteps_prepared_cpu:
                if uses_base_timesteps:
                    self._set_timesteps_cpu(num_inference_steps)
                else:
                    self._video_timesteps_cpu = None
                    self._audio_timesteps_cpu = None
                    self._set_timesteps(num_inference_steps)
            (
                position_ids,
                token_tags,
                video_indices,
                audio_indices,
                text_indices,
            ) = self._move_layout_and_timesteps_to_device(
                layout, move_timesteps=uses_base_timesteps, prepacked=prepacked_h2d
            )
            # The denoise loop indexes both schedules with one counter, and
            # set_timesteps collapses float32 duplicates, so unequal lengths would
            # silently truncate a stream instead of failing.
            if len(self.scheduler.timesteps) != len(self.audio_scheduler.timesteps):
                raise RuntimeError(
                    "MiniMax-H3 video and audio schedules disagree: "
                    f"{len(self.scheduler.timesteps)} vs "
                    f"{len(self.audio_scheduler.timesteps)} steps."
                )
            video_ts_cpu = getattr(self, "_video_timesteps_cpu", None)
            audio_ts_cpu = getattr(self, "_audio_timesteps_cpu", None)
            if (
                video_ts_cpu is None
                or audio_ts_cpu is None
                or len(video_ts_cpu) != len(self.scheduler.timesteps)
                or len(audio_ts_cpu) != len(self.audio_scheduler.timesteps)
            ):
                stacked_ts = torch.stack(
                    (self.scheduler.timesteps, self.audio_scheduler.timesteps)
                ).cpu()
                video_ts_cpu = stacked_ts[0].tolist()
                audio_ts_cpu = stacked_ts[1].tolist()
            row_timestep_plan, ts_idx_bounds = build_row_timestep_plan(
                layout,
                video_ts_cpu,
                audio_ts_cpu,
                condition_video_noise_aug=MINIMAX_H3_KEYFRAME_NOISE_AUG,
                condition_audio_timestep=1.0,
                device=self.device,
            )
            attach_layout_info = getattr(self.transformer, "attach_layout_info", None)
            adaln_plan = None
            sharded_plan = None
            prepare_adaln_plan = getattr(self.transformer, "prepare_adaln_plan", None)
            prepare_sharded_step_plan = getattr(self.transformer, "prepare_sharded_step_plan", None)
            can_use_sharded_interstep = (
                prepare_sharded_step_plan is not None
                and getattr(getattr(self.transformer, "sharder", None), "size", 1) > 1
                and isinstance(self.scheduler, MiniMaxH3Scheduler)
                and isinstance(self.audio_scheduler, MiniMaxH3Scheduler)
                and not getattr(self, "_transformer_quant_dispatchers", None)
                and not getattr(self, "_cuda_graph_runners", None)
                and not (
                    getattr(self, "cache_accelerator", None) and self.cache_accelerator.is_enabled()
                )
            )
            with self.offloader.context_if_requested("transformer"):
                static_context_kwargs: dict[str, Any] = {
                    "encoder_hidden_states": prompt_embeds,
                    "position_ids": position_ids,
                }
                if early_refined_text_embeds is not None:
                    static_context_kwargs["pre_refined_text_embeds"] = early_refined_text_embeds
                static_context = self.prepare_transformer_inputs(
                    "prepare_static_context",
                    **static_context_kwargs,
                )
                resolved_static_context = self.resolve_transformer_inputs(static_context)
                if attach_layout_info is not None and resolved_static_context is not None:
                    attach_layout_info(
                        resolved_static_context,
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
                        cpu_timestep_plan=None,
                        timestep_index_bounds=ts_idx_bounds,
                    )
                if prepare_adaln_plan is not None:
                    unique_ts_list = [unique_timesteps for unique_timesteps, _ in row_timestep_plan]
                    adaln_schedule_key = build_adaln_schedule_key(
                        video_timesteps=video_ts_cpu,
                        audio_timesteps=audio_ts_cpu,
                        present_segments=compute_present_segments(layout),
                        condition_video_noise_aug=MINIMAX_H3_KEYFRAME_NOISE_AUG,
                        condition_audio_timestep=1.0,
                        unique_timesteps_per_step=unique_ts_list,
                    )
                    try:
                        adaln_plan = prepare_adaln_plan(
                            unique_ts_list, schedule_key=adaln_schedule_key
                        )
                    except TypeError:
                        adaln_plan = prepare_adaln_plan(unique_ts_list)
                condition_rows = layout.num_condition_video_rows
                audio_condition_rows = layout.num_condition_audio_rows
                if (
                    can_use_sharded_interstep
                    and resolved_static_context is not None
                    and condition_rows == 0
                    and audio_condition_rows == 0
                ):
                    sharded_plan = prepare_sharded_step_plan(
                        resolved_static_context,
                        token_tags=token_tags,
                        cpu_video_indices=layout.video_indices,
                        cpu_audio_indices=layout.audio_indices,
                        cpu_text_indices=layout.text_indices,
                        num_condition_video_rows=0,
                        num_condition_audio_rows=0,
                        condition_video_latents=None,
                        condition_audio_latents=None,
                        timestep_plan=row_timestep_plan,
                    )
                    if (
                        sharded_plan is not None
                        and self.device.type == "cuda"
                        and self.dtype == torch.bfloat16
                    ):
                        register_h3_to_out_tunable_tactic(
                            sharded_plan.batch_size * sharded_plan.rows_per_rank
                        )
                if use_bcast_cpu_latents:
                    assert latent_bcast_info is not None
                    bcast_group, bcast_group_rank, bcast_src_global_rank = latent_bcast_info
                    latents, audio_latents = self._finish_and_bcast_cpu_latents(
                        latents_future,
                        num_latent_frames=num_latent_frames,
                        latent_height=latent_height,
                        latent_width=latent_width,
                        num_audio_latents=num_audio_latents,
                        bcast_group=bcast_group,
                        bcast_group_rank=bcast_group_rank,
                        bcast_src_global_rank=bcast_src_global_rank,
                    )
                    latents_future = None
                elif latents_future is not None:
                    latents, audio_latents = self._finish_async_cpu_latents(latents_future)
                    latents_future = None
                else:
                    latents, audio_latents = self._prepare_latents(
                        num_latent_frames=num_latent_frames,
                        latent_height=latent_height,
                        latent_width=latent_width,
                        num_audio_latents=num_audio_latents,
                        generator=generator,
                        condition_latents=condition_latents,
                    )
                condition_prefix = latents[:condition_rows][None]
                audio_condition_prefix = (
                    audio_condition_latents[None]
                    if audio_condition_latents is not None
                    else audio_latents[None, :0]
                )
                if (
                    can_use_sharded_interstep
                    and resolved_static_context is not None
                    and sharded_plan is None
                ):
                    sharded_plan = prepare_sharded_step_plan(
                        resolved_static_context,
                        token_tags=token_tags,
                        cpu_video_indices=layout.video_indices,
                        cpu_audio_indices=layout.audio_indices,
                        cpu_text_indices=layout.text_indices,
                        num_condition_video_rows=condition_rows,
                        num_condition_audio_rows=audio_condition_rows,
                        condition_video_latents=condition_prefix if condition_rows > 0 else None,
                        condition_audio_latents=(
                            audio_condition_prefix if audio_condition_rows > 0 else None
                        ),
                        timestep_plan=row_timestep_plan,
                    )
                    if (
                        sharded_plan is not None
                        and self.device.type == "cuda"
                        and self.dtype == torch.bfloat16
                    ):
                        register_h3_to_out_tunable_tactic(
                            sharded_plan.batch_size * sharded_plan.rows_per_rank
                        )
        finally:
            if latents_future is not None:
                latents_future.result()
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
        false_scalar = (
            torch.zeros((), dtype=torch.bool, device=self.device)
            if sharded_plan is not None
            else None
        )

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
            if sharded_plan is not None:
                transformer_kwargs = dict(
                    hidden_states=video_latents,
                    audio_hidden_states=extra_stream_latents["audio"],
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
                    static_context=self.resolve_transformer_inputs(static_context),
                    sharded_plan=sharded_plan,
                )
                if vsa_metadata is not None:
                    transformer_kwargs["vsa_metadata"] = vsa_metadata
                if adaln_plan is not None:
                    transformer_kwargs["precomputed_adaln"] = adaln_plan[index]
                video_gen, audio_gen = self.transformer(**transformer_kwargs)
                assert false_scalar is not None
                v_not_fin = (
                    ~torch.isfinite(video_gen).all() if video_gen.numel() > 0 else false_scalar
                )
                v_nz = video_gen.any() if video_gen.numel() > 0 else false_scalar
                a_not_fin = (
                    ~torch.isfinite(audio_gen).all() if audio_gen.numel() > 0 else false_scalar
                )
                a_nz = audio_gen.any() if audio_gen.numel() > 0 else false_scalar
                if self.device.type == "cuda":
                    step_check_tensors.append(
                        (index, torch.stack([v_not_fin, a_not_fin, v_nz, a_nz]))
                    )
                else:
                    flags = torch.tensor(
                        [
                            int(bool(v_not_fin.item())),
                            int(bool(a_not_fin.item())),
                            int(bool(v_nz.item())),
                            int(bool(a_nz.item())),
                        ],
                        dtype=torch.int32,
                    )
                    dist.all_reduce(flags, op=dist.ReduceOp.SUM, group=sharded_plan.sharder.group)
                    v_nf, a_nf, v_nz_g, a_nz_g = flags.tolist()
                    if v_nf:
                        raise RuntimeError(
                            f"MiniMax-H3 video velocity is not finite at denoising step {index}; "
                            "refusing to emit a corrupt result."
                        )
                    if not v_nz_g:
                        raise RuntimeError(
                            f"MiniMax-H3 video velocity is all zeros at denoising step {index}; "
                            "this decodes to a blank output, so the result is rejected."
                        )
                    if a_nf:
                        raise RuntimeError(
                            f"MiniMax-H3 audio velocity is not finite at denoising step {index}; "
                            "refusing to emit a corrupt result."
                        )
                    if not a_nz_g:
                        raise RuntimeError(
                            f"MiniMax-H3 audio velocity is all zeros at denoising step {index}; "
                            "this decodes to a blank output, so the result is rejected."
                        )
                return video_gen.float(), {"audio": audio_gen.float()}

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
                static_context=self.resolve_transformer_inputs(static_context),
            )
            if vsa_metadata is not None:
                transformer_kwargs["vsa_metadata"] = vsa_metadata
            if adaln_plan is not None:
                transformer_kwargs["precomputed_adaln"] = adaln_plan[index]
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

        denoise_video_init = latents[condition_rows:][None]
        denoise_audio_init = audio_latents[None]
        if sharded_plan is not None:
            denoise_video_init, denoise_audio_init = sharded_plan.slice_initial_latents(
                denoise_video_init,
                denoise_audio_init,
            )

        timer.mark_denoise_start()
        try:
            with self.offloader.context_if_requested("transformer"):
                generated_latents, extra_latents = self.denoise(
                    latents=denoise_video_init,
                    scheduler=self.scheduler,
                    prompt_embeds=prompt_embeds,
                    guidance_scale=1.0,
                    forward_fn=forward_fn,
                    extra_streams={"audio": (denoise_audio_init, self.audio_scheduler)},
                    extra_stream_timesteps={"audio": self.audio_scheduler.timesteps},
                )
            if sharded_plan is not None:
                # Pipeline the tiny 784-byte check all_reduce and the 14.5 MB final latent
                # gather asynchronously on the current stream before the single host sync.
                reduced_flags = None
                if step_check_tensors:
                    reduced_flags = torch.stack([f for _, f in step_check_tensors]).to(torch.int32)
                    dist.all_reduce(
                        reduced_flags, op=dist.ReduceOp.SUM, group=sharded_plan.sharder.group
                    )
                generated_latents, gathered_audio = sharded_plan.gather_latents(
                    generated_latents,
                    extra_latents["audio"],
                )
                extra_latents = {**extra_latents, "audio": gathered_audio}
                cl_ctrl = getattr(self.transformer, "_closed_loop_controller", None)
                if cl_ctrl is not None and hasattr(cl_ctrl, "flush_pending_window"):
                    cl_ctrl.flush_pending_window()
                if reduced_flags is not None:
                    check_results = reduced_flags.tolist()
                    for (step_idx, _), (v_nf, a_nf, v_nz, a_nz) in zip(
                        step_check_tensors, check_results, strict=True
                    ):
                        if v_nf:
                            raise RuntimeError(
                                f"MiniMax-H3 video velocity is not finite at denoising step {step_idx}; "
                                "refusing to emit a corrupt result."
                            )
                        if not v_nz:
                            raise RuntimeError(
                                f"MiniMax-H3 video velocity is all zeros at denoising step {step_idx}; "
                                "this decodes to a blank output, so the result is rejected."
                            )
                        if a_nf:
                            raise RuntimeError(
                                f"MiniMax-H3 audio velocity is not finite at denoising step {step_idx}; "
                                "refusing to emit a corrupt result."
                            )
                        if not a_nz:
                            raise RuntimeError(
                                f"MiniMax-H3 audio velocity is all zeros at denoising step {step_idx}; "
                                "this decodes to a blank output, so the result is rejected."
                            )
        finally:
            if os.environ.get("TRTLLM_H3_DIT_ATTN_LOG_RETRY_COUNTERS", "0").strip().lower() not in (
                "0",
                "false",
                "no",
                "off",
            ):
                from .ops.dit_attn import dump_runtime_retry_counters

                dump_runtime_retry_counters(
                    device=denoise_video_init.device,
                    group=sharded_plan.sharder.group if sharded_plan is not None else None,
                    request_tag=f"S_video={int(latents.shape[0])},S_text={int(prompt_embeds.shape[1])}",
                    reset=True,
                )
            used_sharded_interstep = sharded_plan is not None
            adaln_plan = None
            sharded_plan = None
        if not used_sharded_interstep and step_check_tensors:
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
        latents = (
            generated_latents[0]
            if condition_rows == 0
            else torch.cat((condition_prefix, generated_latents), dim=1)[0]
        )
        audio_latents = extra_latents["audio"][0]
        self._aac_preencode_spec = (
            int(num_frames),
            float(MINIMAX_H3_FPS),
            int(self.audio_vae.config.sampling_rate),
        )
        timer.mark_post_start()
        try:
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
                    "audio": (
                        audio_latents,
                        lambda rows: self._decode_audio(rows, num_audio_latents),
                    )
                },
            )
        except BaseException:
            self._aac_preencode_spec = None
            self._collect_pending_aac_future()
            raise
        self._aac_preencode_spec = None
        timer.mark_end()
        output = timer.fill(
            PipelineOutput(
                video=video,
                audio=audio,
                frame_rate=float(MINIMAX_H3_FPS),
                audio_sample_rate=int(self.audio_vae.config.sampling_rate),
            )
        )
        output._preencoded_audio_aac = self._collect_pending_aac_future()
        logger.info(f"MiniMax-H3 inference completed in {time.time() - pipeline_start:.2f}s")
        return output
