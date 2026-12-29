# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM100 BF16 world_size=1 MiniMax-H3 Modeling V2 target pipeline."""

from __future__ import annotations

import gc
import threading
import time
from contextlib import nullcontext
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image

from tensorrt_llm._torch.visual_gen.checkpoints import WeightLoader
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from ..components.linear import TensorParallelSubgroup
from ..components.text_encoder import encode_text_tokens
from ..components.vae import _prepare_audio_vae_decoder
from ..ops.text_attention import text_causal_attention_available
from ..ops.vsa import build_h3_vsa_metadata
from ..packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_FPS,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    MINIMAX_H3_TEXT_TAG,
    MiniMaxH3PackedSequence,
    audio_latent_num_frames,
    build_packed_sequence_cached,
    build_row_timestep_plan_u1,
    build_t2va_gpu_geometry,
    build_t2va_timestep_plan_specs,
    patchify_video_latents,
    video_latent_num_frames,
)
from ..pipeline import H3PipelineBase, _check_denoise_step, _component_skipped
from ..target_utils import normalize_bf16_sm100_config
from .attention import H3Bf16Sm100U1Attention
from .kernels.gemm_gated_res_cute import ensure_down_proj_precompiled
from .kernels.step_boundary_triton import (
    IS_TRITON_AVAILABLE,
    STEP_CHECK_NONFINITE_BIT,
    STEP_CHECK_NONZERO_BIT,
    h3_build_t2va_layout_gpu,
    h3_check_velocity_triton,
    h3_fill_ts_and_adaln_t2va_gpu,
)
from .runtime_state import U1RuntimeState, u1_runtime_state_context
from .transformer import H3Bf16Sm100U1Transformer3DModel
from .vae import H3Bf16Sm100U1TiledVAE, decode_u1_video, prepare_u1_vae_decoder


def _validate_step_check_flags(
    flags_rows: list[list[int]],
    step_check_indices: list[int],
) -> None:
    """Validate step velocity finiteness / non-zero flags with exact rejection semantics."""
    for step_idx in step_check_indices:
        v_flags, a_flags = flags_rows[step_idx]
        if v_flags & STEP_CHECK_NONFINITE_BIT:
            raise RuntimeError(
                f"MiniMax-H3 video velocity is not finite at denoising step {step_idx}; "
                "refusing to emit a corrupt result."
            )
        if not (v_flags & STEP_CHECK_NONZERO_BIT):
            raise RuntimeError(
                f"MiniMax-H3 video velocity is all zeros at denoising step {step_idx}; "
                "this decodes to a blank output, so the result is rejected."
            )
        if a_flags & STEP_CHECK_NONFINITE_BIT:
            raise RuntimeError(
                f"MiniMax-H3 audio velocity is not finite at denoising step {step_idx}; "
                "refusing to emit a corrupt result."
            )
        if not (a_flags & STEP_CHECK_NONZERO_BIT):
            raise RuntimeError(
                f"MiniMax-H3 audio velocity is all zeros at denoising step {step_idx}; "
                "this decodes to a blank output, so the result is rejected."
            )


def _validate_step_check_tensors(
    step_check_tensors: list[tuple[int, torch.Tensor]],
    check_results: list[list[bool]],
) -> None:
    """Validate fallback boolean step-check tensor rows with exact rejection semantics."""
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


_T2VA_UNIQUE_TS_DEV_CACHE_MAX = 8


def _extract_schedule_lists(
    video_timesteps: Any,
    audio_timesteps: Any,
) -> tuple[list[float], list[float]]:
    """Read video and audio schedules to CPU lists in at most one batched transfer."""
    if (
        isinstance(video_timesteps, torch.Tensor)
        and isinstance(audio_timesteps, torch.Tensor)
        and video_timesteps.is_cuda
        and audio_timesteps.is_cuda
        and video_timesteps.device == audio_timesteps.device
        and video_timesteps.dtype == audio_timesteps.dtype
        and video_timesteps.ndim == 1
        and audio_timesteps.ndim == 1
    ):
        vid_list, aud_list = (
            torch.stack((video_timesteps, audio_timesteps), dim=0).detach().cpu().tolist()
        )
        return [float(val) for val in vid_list], [float(val) for val in aud_list]

    video_ts_cpu = (
        [float(val) for val in video_timesteps.detach().cpu().tolist()]
        if isinstance(video_timesteps, torch.Tensor)
        else [float(val) for val in video_timesteps]
    )
    audio_ts_cpu = (
        [float(val) for val in audio_timesteps.detach().cpu().tolist()]
        if isinstance(audio_timesteps, torch.Tensor)
        else [float(val) for val in audio_timesteps]
    )
    return video_ts_cpu, audio_ts_cpu


class MiniMaxH3Bf16Sm100U1Pipeline(H3PipelineBase):
    """Single-GPU SM100 BF16 target pipeline for MiniMax-H3 (CUDA Graph OFF)."""

    @staticmethod
    def _normalize_pipeline_config(
        pipeline_config: DiffusionPipelineConfig,
    ) -> DiffusionPipelineConfig:
        return normalize_bf16_sm100_config(pipeline_config, internal_backend="VANILLA")

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        pipeline_config = self._normalize_pipeline_config(pipeline_config)
        self.text_encoder_tp_size = 1
        self._text_encoder_tp_group = None
        self._text_encoder_checkpoint_dir: str | None = None
        self.workflow = pipeline_config.extra_attrs.get("workflow", "fl2va")
        self._runtime_state = U1RuntimeState()
        self._pinned_latent_cache: dict[
            tuple[tuple[int, ...], tuple[int, ...], str, int | None],
            tuple[torch.Tensor, torch.Tensor, torch.cuda.Event],
        ] = {}
        self._pinned_step_check_cache: dict[
            tuple[int, int, torch.dtype, str, int | None],
            tuple[torch.Tensor, torch.cuda.Event],
        ] = {}
        with u1_runtime_state_context(self._runtime_state):
            super().__init__(pipeline_config)

    def _configure_scheduler_shifts(self) -> None:
        if self.scheduler is not None:
            self.scheduler.set_shift(self.VIDEO_SCHEDULER_SHIFT)
        if self.audio_scheduler is not None:
            self.audio_scheduler.set_shift(self.AUDIO_SCHEDULER_SHIFT)

    def _load_fused_text_encoder(self, checkpoint_dir: str, device: torch.device):
        from ..components.text_encoder_tp import MiniMaxH3TensorParallelTextEncoder

        text_encoder_mapping = TensorParallelSubgroup(1, 0, None)
        text_encoder = MiniMaxH3TensorParallelTextEncoder.from_pretrained_config(
            checkpoint_dir, text_encoder_mapping, device
        )
        weights = WeightLoader(components=PipelineComponent.TEXT_ENCODER).load_weights(
            checkpoint_dir, text_encoder_mapping, prefetch=True
        )
        text_encoder.load_weights(weights)
        return text_encoder.eval()

    def _load_text_encoder(self, checkpoint_dir, device, offloaded):
        self._text_encoder_checkpoint_dir = checkpoint_dir
        sleep_active = (
            getattr(self, "_sleep_loading", False)
            or getattr(self, "_sleep_manager", None) is not None
        )
        if (
            device.type == "cuda"
            and self.workflow != "ref2va"
            and not sleep_active
            and text_causal_attention_available()
        ):
            logger.info("MiniMax-H3 loading fused 50-layer text-only encoder at tp_size=1")
            load_device = torch.device("cpu") if "text_encoder" in offloaded else device
            return self._load_fused_text_encoder(checkpoint_dir, load_device)
        return super()._load_text_encoder(checkpoint_dir, device, offloaded)

    def _encode_text_tokens(
        self, token_ids: list[int], vision_inputs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        runtime = self.offloader.offload_pipeline
        try:
            if runtime is not None:
                self.text_encoder = runtime.components["text_encoder"]
            if getattr(self.text_encoder, "_text_encoder_is_fused", False):
                if vision_inputs:
                    checkpoint_dir = getattr(self, "_text_encoder_checkpoint_dir", None)
                    if checkpoint_dir is None:
                        raise RuntimeError(
                            "MiniMax-H3 fused text encoder cannot fall back to vision inputs "
                            "without a checkpoint directory."
                        )
                    old_encoder = self.text_encoder
                    try:
                        if runtime is not None:
                            runtime.cleanup()
                        old_encoder.to("cpu")
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        candidate = super()._load_text_encoder(
                            checkpoint_dir,
                            self.device,
                            self.offloader.requested_components(),
                        )
                        with self.offloader.replacing_component("text_encoder", candidate):
                            embeds = encode_text_tokens(
                                candidate,
                                self.processor,
                                token_ids,
                                vision_inputs,
                                device=self.device,
                                dtype=self.dtype,
                                offloader=self.offloader,
                            )
                            if runtime is None:
                                self.text_encoder = candidate
                    except BaseException as error:
                        selected = (
                            runtime.components["text_encoder"] if runtime else self.text_encoder
                        )
                        self.offloader.release_call_traceback(error)
                        gc.collect()
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        if (
                            "text_encoder" not in self.offloader.requested_components()
                            and selected is old_encoder
                        ):
                            old_encoder.to(self.device)
                        raise
                    return embeds
                input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
                with self.offloader.context_if_requested("text_encoder"):
                    return self.text_encoder.encode(input_ids).to(
                        device=self.device, dtype=self.dtype
                    )
            return super()._encode_text_tokens(token_ids, vision_inputs)
        finally:
            if runtime is not None:
                if self.text_encoder is not runtime.components["text_encoder"]:
                    self.text_encoder = runtime.components["text_encoder"]
                runtime.release_discarded_pinned_cache()

    def _init_transformer(self) -> None:
        self.transformer = H3Bf16Sm100U1Transformer3DModel(
            self.pipeline_config.primary_model_config,
            attention_cls=H3Bf16Sm100U1Attention,
        )

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list[str | PipelineComponent]] = None,
        **kwargs: object,
    ) -> None:
        skip_list = list(skip_components or [])
        load_vae = not _component_skipped(skip_list, PipelineComponent.VAE)
        super().load_standard_components(
            checkpoint_dir,
            device,
            skip_components=[*skip_list, PipelineComponent.VAE] if load_vae else skip_list,
            **kwargs,
        )
        if load_vae:
            self.vae = H3Bf16Sm100U1TiledVAE.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.VAE,
                torch_dtype=torch.float32,
            ).to(device)
            self.vae.eval()

    def post_load_weights(self) -> None:
        with u1_runtime_state_context(self._runtime_state):
            self._post_load_weights_impl()

    def _post_load_weights_impl(self) -> None:
        super(H3PipelineBase, self).post_load_weights()
        self._configure_scheduler_shifts()
        if self.vae is not None and self.device.type == "cuda":
            prepare_u1_vae_decoder(self.vae)
        if self.audio_vae is not None:
            removed = _prepare_audio_vae_decoder(self.audio_vae)
            if removed:
                logger.info(
                    f"MiniMax-H3 audio VAE: folded {removed} weight_norm modules into static weights"
                )
        if self.device.type == "cuda":
            ensure_down_proj_precompiled(self.device)

    def _clear_runtime_caches(self) -> None:
        """Release GPU and pinned host runtime caches held by the u1 target."""
        pinned_latent = getattr(self, "_pinned_latent_cache", None)
        if pinned_latent is not None:
            pinned_latent.clear()
        pinned_step = getattr(self, "_pinned_step_check_cache", None)
        if pinned_step is not None:
            pinned_step.clear()
        if getattr(self, "_runtime_state", None) is not None:
            self._runtime_state.cleanup()
        decoder = getattr(getattr(self, "vae", None), "decoder", None)
        if decoder is not None:
            rope_3d = getattr(decoder, "_cached_rope_tables", None)
            if rope_3d is not None:
                rope_3d.clear()
            rope_2d = getattr(decoder, "_cached_rope_tables_2d", None)
            if rope_2d is not None:
                rope_2d.clear()

    def _release_attention_runtimes(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u1_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            super()._release_attention_runtimes()
            self._clear_runtime_caches()

    def sleep(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u1_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            super().sleep()

    def wake_up(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u1_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            super().wake_up()

    def cleanup(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u1_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            if (
                self.device.type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_initialized()
            ):
                torch.cuda.synchronize(self.device)
            self._clear_runtime_caches()
            super().cleanup()

    def torch_compile(self) -> None:
        """Compile dynamic blocks without CUDA graph replay or graph benchmarking."""
        with u1_runtime_state_context(self._runtime_state):
            self._torch_compile_impl()

    def _torch_compile_impl(self) -> None:
        self._remove_nccl_window_tensor_scope_hooks()
        tc_config = self.pipeline_config.torch_compile
        options = {
            "triton.cudagraphs": False,
            "autotune_cudagraph_benchmarking": False,
        }

        def compile_block(module):
            compiled = torch.compile(
                module,
                dynamic=True,
                fullgraph=tc_config.enable_fullgraph,
                options=options,
            )
            return compiled

        for name, model in self.transformer_quant_models():
            if model is None:
                logger.warning(f"torch.compile: component '{name}' not found, skipping")
                continue
            blocks_attr = self._find_transformer_blocks(model)
            if blocks_attr:
                for block_name in blocks_attr:
                    blocks = getattr(model, block_name)
                    logger.info(
                        f"torch.compile: {name}.{block_name} "
                        f"({len(blocks)} blocks, dynamic=True, cudagraphs=False)"
                    )
                    setattr(
                        model,
                        block_name,
                        torch.nn.ModuleList(compile_block(block) for block in blocks),
                    )
            else:
                self.set_submodule(name, compile_block(model))
        self._publish_denoise_step(None)
        self._install_nccl_window_tensor_scope_hooks()
        if self.vae is not None:
            blocks = self.vae.decoder.transformer_blocks
            logger.info(
                f"torch.compile: vae.decoder.transformer_blocks "
                f"({len(blocks)} blocks, dynamic=True, cudagraphs=False)"
            )
            self.vae.decoder.transformer_blocks = torch.nn.ModuleList(
                compile_block(block) for block in blocks
            )

    def _decode_video(
        self,
        rows: torch.Tensor,
        num_condition_rows: int,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
    ) -> torch.Tensor:
        with u1_runtime_state_context(self._runtime_state):
            return decode_u1_video(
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

    def _get_pinned_latent_buffers(
        self,
        video_shape: tuple[int, ...],
        audio_shape: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]:
        """Return reusable pinned host staging buffers + DMA completion event (main thread only)."""
        cache = getattr(self, "_pinned_latent_cache", None)
        if cache is None:
            cache = {}
            self._pinned_latent_cache = cache
        key = (video_shape, audio_shape, self.device.type, self.device.index)
        entry = cache.get(key)
        if entry is not None:
            return entry
        with torch.inference_mode(False), torch.no_grad():
            video_pin = torch.empty(video_shape, dtype=torch.float32, pin_memory=prefer_pinned())
            audio_pin = torch.empty(audio_shape, dtype=torch.float32, pin_memory=prefer_pinned())
        copy_done = torch.cuda.Event()
        if len(cache) >= 2:
            cache.clear()
        entry = (video_pin, audio_pin, copy_done)
        cache[key] = entry
        return entry

    def _get_pinned_step_check_buffer(
        self,
        num_steps: int,
        cols: int = 2,
        dtype: torch.dtype = torch.int32,
    ) -> tuple[torch.Tensor, torch.cuda.Event]:
        """Return reusable pinned host buffer + completion event for async step-check D2H."""
        cache = getattr(self, "_pinned_step_check_cache", None)
        if cache is None:
            cache = {}
            self._pinned_step_check_cache = cache
        key = (int(num_steps), int(cols), dtype, self.device.type, self.device.index)
        entry = cache.get(key)
        if entry is not None:
            return entry
        with torch.inference_mode(False), torch.no_grad():
            host_pin = torch.empty(
                (int(num_steps), int(cols)), dtype=dtype, pin_memory=prefer_pinned()
            )
        copy_done = torch.cuda.Event()
        if len(cache) >= 4:
            cache.clear()
        entry = (host_pin, copy_done)
        cache[key] = entry
        return entry

    @staticmethod
    def _build_row_timestep_plans(
        layout: MiniMaxH3PackedSequence,
        video_timesteps: Any,
        audio_timesteps: Any,
        device: torch.device,
        *,
        preextracted_schedules: Optional[tuple[list[float], list[float]]] = None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
        """Build CPU and device per-step ``(unique_ts, ts_idx)`` plans with batched transfers."""
        if preextracted_schedules is not None:
            video_ts_cpu, audio_ts_cpu = preextracted_schedules
        else:
            video_ts_cpu, audio_ts_cpu = _extract_schedule_lists(video_timesteps, audio_timesteps)
        cond_video_ts_cpu = [max(val, MINIMAX_H3_KEYFRAME_NOISE_AUG) for val in video_ts_cpu]
        cond_audio_ts_cpu = [1.0] * len(video_ts_cpu)

        row_timestep_plan_cpu = build_row_timestep_plan_u1(
            layout,
            video_ts_cpu,
            audio_ts_cpu,
            cond_video_ts_cpu,
            cond_audio_ts_cpu,
        )
        if not row_timestep_plan_cpu:
            return row_timestep_plan_cpu, []

        all_unique_dev = torch.cat([unique_ts for unique_ts, _ in row_timestep_plan_cpu], dim=0).to(
            device
        )
        unique_counts = [int(unique_ts.shape[0]) for unique_ts, _ in row_timestep_plan_cpu]
        unique_ts_dev_list = all_unique_dev.split(unique_counts, dim=0)
        ts_idx_dev_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        row_timestep_plan: list[tuple[torch.Tensor, torch.Tensor]] = []
        for unique_ts_dev, (_, ts_idx_cpu) in zip(
            unique_ts_dev_list, row_timestep_plan_cpu, strict=True
        ):
            cached = ts_idx_dev_cache.get(id(ts_idx_cpu))
            if cached is not None and cached[0] is ts_idx_cpu:
                ts_idx_dev = cached[1]
            else:
                ts_idx_dev = ts_idx_cpu.to(device)
                ts_idx_dev_cache[id(ts_idx_cpu)] = (ts_idx_cpu, ts_idx_dev)
            row_timestep_plan.append((unique_ts_dev, ts_idx_dev))
        return row_timestep_plan_cpu, row_timestep_plan

    @staticmethod
    def _build_t2va_gpu_timestep_plan(
        token_tags: torch.Tensor,
        *,
        n_text: int,
        n_audio: int,
        n_video: int,
        video_timesteps: Any,
        audio_timesteps: Any,
        device: torch.device,
        preextracted_schedules: Optional[tuple[list[float], list[float]]] = None,
    ) -> Optional[
        tuple[
            list[tuple[torch.Tensor, torch.Tensor]],
            dict[int, tuple[torch.Tensor, torch.Tensor]],
            dict[int, tuple[torch.Tensor, int, int]],
            tuple[tuple[float, ...], ...],
        ]
    ]:
        """Build per-step ``(unique_ts, ts_idx_i32)``, ``adaln_i32``, and CPU ``schedule_key``."""
        if preextracted_schedules is not None:
            video_ts_cpu, audio_ts_cpu = preextracted_schedules
        else:
            video_ts_cpu, audio_ts_cpu = _extract_schedule_lists(video_timesteps, audio_timesteps)
        has_default_rows = (n_text + n_video) > 0
        has_audio_rows = n_audio > 0
        specs = build_t2va_timestep_plan_specs(
            video_ts_cpu,
            audio_ts_cpu,
            has_default_rows=has_default_rows,
            has_audio_rows=has_audio_rows,
        )
        if specs is None:
            return None
        if not specs:
            return [], {}, {}, ()

        schedule_key: tuple[tuple[float, ...], ...] = tuple(
            tuple(float(np.float32(val)) for val in u_vals) for u_vals, _, _ in specs
        )

        from .runtime_state import get_u1_runtime_state

        ts_cache_key = (schedule_key, device.type, device.index)
        rt_state = get_u1_runtime_state()
        ts_cache = rt_state.t2va_unique_ts_dev_cache if rt_state is not None else None
        cached_dev_ts = ts_cache.get(ts_cache_key) if ts_cache is not None else None
        if cached_dev_ts is not None:
            _, unique_ts_dev_list = cached_dev_ts
        else:
            flat_unique = [val for u_vals in schedule_key for val in u_vals]
            counts = [len(u_vals) for u_vals in schedule_key]
            with torch.inference_mode(False), torch.no_grad():
                all_unique_dev = torch.tensor(flat_unique, dtype=torch.float32, device=device)
                unique_ts_dev_list = tuple(all_unique_dev.split(counts, dim=0))
            if ts_cache is not None:
                if len(ts_cache) >= _T2VA_UNIQUE_TS_DEV_CACHE_MAX:
                    ts_cache.clear()
                ts_cache[ts_cache_key] = (all_unique_dev, unique_ts_dev_list)

        pattern_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        row_timestep_plan: list[tuple[torch.Tensor, torch.Tensor]] = []
        precomputed_adaln_by_ts_idx: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        prevalidated_ts_idx_bounds: dict[int, tuple[torch.Tensor, int, int]] = {}
        for unique_ts_dev, (_, v_rank, a_rank) in zip(unique_ts_dev_list, specs, strict=True):
            key = (v_rank, a_rank)
            cached = pattern_cache.get(key)
            if cached is None:
                ts_idx_dev, adaln_i32 = h3_fill_ts_and_adaln_t2va_gpu(
                    token_tags,
                    n_text=n_text,
                    n_audio=n_audio,
                    video_rank=v_rank,
                    audio_rank=a_rank,
                    ts_dtype=torch.int32,
                )
                pattern_cache[key] = (ts_idx_dev, adaln_i32)
                active_ranks = []
                if has_default_rows:
                    active_ranks.append(v_rank)
                if has_audio_rows:
                    active_ranks.append(a_rank)
                if active_ranks:
                    prevalidated_ts_idx_bounds[id(ts_idx_dev)] = (
                        ts_idx_dev,
                        min(active_ranks),
                        max(active_ranks),
                    )
                precomputed_adaln_by_ts_idx[id(ts_idx_dev)] = (ts_idx_dev, adaln_i32)
            else:
                ts_idx_dev = cached[0]
            row_timestep_plan.append((unique_ts_dev, ts_idx_dev))
        return (
            row_timestep_plan,
            precomputed_adaln_by_ts_idx,
            prevalidated_ts_idx_bounds,
            schedule_key,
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
        output_type: str = "pt",
    ) -> PipelineOutput:
        with u1_runtime_state_context(self._runtime_state):
            return self._forward_impl(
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

    def _forward_impl(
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
        output_type: str = "pt",
    ) -> PipelineOutput:
        if output_type not in ("pt", "latent"):
            raise ValueError(
                f"MiniMax-H3 output_type must be 'pt' or 'latent', got {output_type!r}."
            )
        if output_type == "latent":
            return super()._forward(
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

        can_overlap_randn = (
            conditioning is None
            and not keyframes
            and not references
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and self.vae is not None
            and self.audio_vae is not None
            and generator is not None
            and generator.device.type == "cpu"
        )
        async_latents_ready = False
        timesteps_already_set = False
        preextracted_schedules: Optional[tuple[list[float], list[float]]] = None
        video_pin: Optional[torch.Tensor] = None
        audio_pin: Optional[torch.Tensor] = None
        pin_copy_done: Optional[torch.cuda.Event] = None
        proven_t2va_counts: Optional[tuple[int, int, int]] = None
        text_token_tags_cpu: Optional[torch.Tensor] = None

        if conditioning is None:
            audio_condition_latents = None
            if can_overlap_randn:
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
                video_pin, audio_pin, pin_copy_done = self._get_pinned_latent_buffers(
                    video_shape, audio_shape
                )
                pin_copy_done.synchronize()
                randn_exc: Optional[BaseException] = None

                def _draw_cpu_latents() -> None:
                    nonlocal randn_exc
                    try:
                        with torch.inference_mode(False), torch.no_grad():
                            torch.randn(
                                video_shape,
                                generator=generator,
                                out=video_pin,
                            )
                            torch.randn(
                                audio_shape,
                                generator=generator,
                                out=audio_pin,
                            )
                    except BaseException as exc:
                        randn_exc = exc

                randn_thread = threading.Thread(
                    target=_draw_cpu_latents,
                    name="h3-cpu-randn",
                    daemon=True,
                )
                randn_thread.start()
                try:
                    self._set_timesteps(num_inference_steps)
                    if len(self.scheduler.timesteps) != len(self.audio_scheduler.timesteps):
                        raise RuntimeError(
                            "MiniMax-H3 video and audio schedules disagree: "
                            f"{len(self.scheduler.timesteps)} vs "
                            f"{len(self.audio_scheduler.timesteps)} steps."
                        )
                    preextracted_schedules = _extract_schedule_lists(
                        self.scheduler.timesteps, self.audio_scheduler.timesteps
                    )
                    timesteps_already_set = True
                    prompt_embeds, text_token_tags = self._encode_prompt(prompt, keyframes)
                finally:
                    randn_thread.join()
                if randn_exc is not None:
                    raise randn_exc
                async_latents_ready = True
            else:
                prompt_embeds, text_token_tags = self._encode_prompt(prompt, keyframes)

            text_token_tags_cpu = text_token_tags
            patch_size = self.transformer.config.patch_size
            use_gpu_t2va_layout = (
                IS_TRITON_AVAILABLE
                and not keyframes
                and not references
                and self.device.type == "cuda"
                and torch.cuda.is_available()
                and patch_size[0] == 1
                and latent_height % patch_size[1] == 0
                and latent_width % patch_size[2] == 0
                and text_token_tags.ndim == 1
                and getattr(self.transformer, "_supports_step_check_out", False)
            )
            n_text = 0
            all_text_tag_one = False
            if use_gpu_t2va_layout:
                n_text = int(text_token_tags.shape[0])
                if n_text == 0:
                    all_text_tag_one = True
                    text_tags_ok = True
                else:
                    all_text_tag_one = bool((text_token_tags == MINIMAX_H3_TEXT_TAG).all().item())
                    if all_text_tag_one:
                        text_tags_ok = True
                    else:
                        t_min = int(text_token_tags.min().item())
                        t_max = int(text_token_tags.max().item())
                        text_tags_ok = 0 <= t_min and t_max < 3
                use_gpu_t2va_layout = text_tags_ok

            if use_gpu_t2va_layout:
                frame_grid_gpu, temp_offsets_gpu, width_ends_gpu = build_t2va_gpu_geometry(
                    latent_height,
                    latent_width,
                    patch_size[1],
                    patch_size[2],
                    num_latent_frames,
                    self.device,
                    cache=self._runtime_state.t2va_gpu_geometry_cache,
                )
                text_tags_gpu = (
                    None
                    if all_text_tag_one
                    else text_token_tags.to(device=self.device, dtype=torch.long)
                )
                position_ids, token_tags, video_indices, audio_indices, text_indices = (
                    h3_build_t2va_layout_gpu(
                        n_text=n_text,
                        text_tags_gpu=text_tags_gpu,
                        all_text_tag_one=all_text_tag_one,
                        frame_grid_gpu=frame_grid_gpu,
                        temp_offsets_gpu=temp_offsets_gpu,
                        width_ends_gpu=width_ends_gpu,
                        n_audio_latents=num_audio_latents,
                        num_latent_frames=num_latent_frames,
                        audio_channels=MINIMAX_H3_AUDIO_CHANNELS,
                    )
                )
                n_audio = int(audio_indices.numel())
                n_video = int(video_indices.numel())
                seq_len = n_text + n_audio + n_video
                layout = MiniMaxH3PackedSequence(
                    sequence_length=seq_len,
                    position_ids=position_ids,
                    token_tags=token_tags,
                    video_indices=video_indices,
                    audio_indices=audio_indices,
                    text_indices=text_indices,
                    num_condition_video_rows=0,
                    num_condition_audio_rows=0,
                )
                proven_t2va_counts = (n_text, n_audio, n_video)
                condition_latents = None
            else:
                layout = build_packed_sequence_cached(
                    text_token_tags,
                    num_latent_frames,
                    latent_height,
                    latent_width,
                    num_audio_latents,
                    patch_size,
                    keyframe_anchors,
                )
                condition_latents = self._encode_keyframes(
                    keyframes,
                    latent_height,
                    latent_width,
                    generator,
                )
                position_ids = layout.position_ids.to(self.device)
                token_tags = layout.token_tags.to(self.device)
                video_indices = layout.video_indices.to(self.device)
                audio_indices = layout.audio_indices.to(self.device)
                text_indices = layout.text_indices.to(self.device)
        else:
            prompt_embeds, layout, condition_latents, audio_condition_latents = conditioning
            position_ids = layout.position_ids.to(self.device)
            token_tags = layout.token_tags.to(self.device)
            video_indices = layout.video_indices.to(self.device)
            audio_indices = layout.audio_indices.to(self.device)
            text_indices = layout.text_indices.to(self.device)

        if async_latents_ready:
            assert video_pin is not None and audio_pin is not None and pin_copy_done is not None
            copy_stream = torch.cuda.current_stream(self.device)
            latents_dev = video_pin.to(self.device, non_blocking=True)
            audio_latents = audio_pin.to(self.device, non_blocking=True)
            pin_copy_done.record(copy_stream)
            latents = patchify_video_latents(
                latents_dev,
                self.transformer.config.patch_size,
            )
        else:
            latents, audio_latents = self._prepare_latents(
                num_latent_frames=num_latent_frames,
                latent_height=latent_height,
                latent_width=latent_width,
                num_audio_latents=num_audio_latents,
                generator=generator,
                condition_latents=condition_latents,
            )

        if not timesteps_already_set:
            self._set_timesteps(num_inference_steps)
            if len(self.scheduler.timesteps) != len(self.audio_scheduler.timesteps):
                raise RuntimeError(
                    "MiniMax-H3 video and audio schedules disagree: "
                    f"{len(self.scheduler.timesteps)} vs "
                    f"{len(self.audio_scheduler.timesteps)} steps."
                )
            preextracted_schedules = _extract_schedule_lists(
                self.scheduler.timesteps, self.audio_scheduler.timesteps
            )

        precomputed_adaln_by_ts_idx: Optional[dict[int, tuple[torch.Tensor, torch.Tensor]]] = None
        prevalidated_ts_idx_bounds: Optional[dict[int, tuple[torch.Tensor, int, int]]] = None
        row_timestep_plan_cpu: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None
        t2va_schedule_key: Optional[tuple[tuple[float, ...], ...]] = None
        if proven_t2va_counts is not None:
            gpu_plan = self._build_t2va_gpu_timestep_plan(
                token_tags,
                n_text=proven_t2va_counts[0],
                n_audio=proven_t2va_counts[1],
                n_video=proven_t2va_counts[2],
                video_timesteps=self.scheduler.timesteps,
                audio_timesteps=self.audio_scheduler.timesteps,
                device=self.device,
                preextracted_schedules=preextracted_schedules,
            )
            if gpu_plan is not None:
                (
                    row_timestep_plan,
                    precomputed_adaln_by_ts_idx,
                    prevalidated_ts_idx_bounds,
                    t2va_schedule_key,
                ) = gpu_plan
            else:
                assert text_token_tags_cpu is not None
                layout = build_packed_sequence_cached(
                    text_token_tags_cpu,
                    num_latent_frames,
                    latent_height,
                    latent_width,
                    num_audio_latents,
                    self.transformer.config.patch_size,
                    keyframe_anchors,
                )
                proven_t2va_counts = None
                row_timestep_plan_cpu, row_timestep_plan = self._build_row_timestep_plans(
                    layout,
                    self.scheduler.timesteps,
                    self.audio_scheduler.timesteps,
                    self.device,
                    preextracted_schedules=preextracted_schedules,
                )
        else:
            row_timestep_plan_cpu, row_timestep_plan = self._build_row_timestep_plans(
                layout,
                self.scheduler.timesteps,
                self.audio_scheduler.timesteps,
                self.device,
                preextracted_schedules=preextracted_schedules,
            )

        attach_layout_info = getattr(self.transformer, "attach_layout_info", None)
        adaln_plan = None
        prepare_adaln_plan = getattr(self.transformer, "prepare_adaln_plan", None)
        with self.offloader.context_if_requested("transformer"):
            static_context = self.prepare_transformer_inputs(
                "prepare_static_context",
                encoder_hidden_states=prompt_embeds,
                position_ids=position_ids,
            )
            resolved_static_context = self.resolve_transformer_inputs(static_context)
            if attach_layout_info is not None and resolved_static_context is not None:
                if proven_t2va_counts is not None:
                    attach_layout_info(
                        resolved_static_context,
                        token_tags=token_tags,
                        video_indices=video_indices,
                        audio_indices=audio_indices,
                        text_indices=text_indices,
                        num_condition_video_rows=0,
                        timestep_plan=row_timestep_plan,
                        proven_t2va_counts=proven_t2va_counts,
                        precomputed_adaln_by_ts_idx=precomputed_adaln_by_ts_idx,
                        prevalidated_ts_idx_bounds=prevalidated_ts_idx_bounds,
                    )
                else:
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
                        cpu_timestep_plan=row_timestep_plan_cpu,
                    )
            if prepare_adaln_plan is not None:
                if t2va_schedule_key is not None:
                    sched_key = t2va_schedule_key
                elif row_timestep_plan_cpu is not None:
                    sched_key = tuple(tuple(ts.tolist()) for ts, _ in row_timestep_plan_cpu)
                else:
                    sched_key = None
                adaln_plan = prepare_adaln_plan(
                    [unique_timesteps for unique_timesteps, _ in row_timestep_plan],
                    schedule_key=sched_key,
                )
        condition_rows = layout.num_condition_video_rows
        condition_prefix = latents[:condition_rows][None]
        audio_condition_rows = layout.num_condition_audio_rows
        audio_condition_prefix = (
            audio_condition_latents[None]
            if audio_condition_latents is not None
            else audio_latents[None, :0]
        )
        attention_timesteps = 1.0 - torch.minimum(
            self.scheduler.timesteps, self.audio_scheduler.timesteps
        )

        vsa_metadata = None
        if vsa:
            patch = self.transformer.config.patch_size
            grid = tuple(
                size // patch_dim
                for size, patch_dim in zip(
                    (num_latent_frames, latent_height, latent_width), patch, strict=True
                )
            )
            vsa_metadata = build_h3_vsa_metadata(
                (text_indices.numel(), audio_indices.numel(), grid),
                sparse.vsa_sparsity,
                self.device,
            )

        num_steps = len(row_timestep_plan)
        supports_fused_check = bool(getattr(self.transformer, "_supports_step_check_out", False))
        use_fused_step_check = self.device.type == "cuda" and IS_TRITON_AVAILABLE and num_steps > 0
        step_check_flags = (
            torch.zeros((num_steps, 2), dtype=torch.int32, device=self.device)
            if use_fused_step_check
            else None
        )
        step_check_indices: list[int] = []
        step_check_tensors: list[tuple[int, torch.Tensor]] = []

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

            step_check_done: Optional[list[bool]] = None
            if step_check_flags is not None and 0 <= index < num_steps:
                step_check_done = [False]
                if supports_fused_check:
                    transformer_kwargs["step_check_out"] = (
                        step_check_flags,
                        index * 2,
                        condition_rows,
                        audio_condition_rows,
                        step_check_done,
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
            if step_check_done is not None:
                assert step_check_flags is not None
                if not step_check_done[0]:
                    h3_check_velocity_triton(
                        video_gen, audio_gen, step_check_flags, check_offset=index * 2
                    )
                step_check_indices.append(index)
            elif self.device.type == "cuda":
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
        sync_step_check_before_decode = self.device.type != "cuda" or not torch.cuda.is_available()
        deferred_step_check_kind: Optional[str] = None
        deferred_step_check_pin: Optional[torch.Tensor] = None
        deferred_step_check_done: Optional[torch.cuda.Event] = None
        if step_check_flags is not None and step_check_indices:
            if sync_step_check_before_decode:
                _validate_step_check_flags(step_check_flags.tolist(), step_check_indices)
            else:
                step_check_pin, step_check_done = self._get_pinned_step_check_buffer(
                    int(step_check_flags.shape[0]),
                    int(step_check_flags.shape[1]),
                    dtype=step_check_flags.dtype,
                )
                primary_stream = torch.cuda.current_stream(self.device)
                step_check_pin.copy_(step_check_flags, non_blocking=True)
                step_check_done.record(primary_stream)
                deferred_step_check_kind = "flags"
                deferred_step_check_pin = step_check_pin
                deferred_step_check_done = step_check_done
        elif step_check_tensors:
            stacked_checks = torch.stack([flags for _, flags in step_check_tensors])
            if sync_step_check_before_decode or not stacked_checks.is_cuda:
                _validate_step_check_tensors(step_check_tensors, stacked_checks.tolist())
            else:
                step_check_pin, step_check_done = self._get_pinned_step_check_buffer(
                    int(stacked_checks.shape[0]),
                    int(stacked_checks.shape[1]),
                    dtype=stacked_checks.dtype,
                )
                primary_stream = torch.cuda.current_stream(self.device)
                step_check_pin.copy_(stacked_checks, non_blocking=True)
                step_check_done.record(primary_stream)
                deferred_step_check_kind = "tensors"
                deferred_step_check_pin = step_check_pin
                deferred_step_check_done = step_check_done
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
        if deferred_step_check_kind is not None:
            assert deferred_step_check_done is not None
            assert deferred_step_check_pin is not None
            deferred_step_check_done.synchronize()
            if deferred_step_check_kind == "flags":
                _validate_step_check_flags(deferred_step_check_pin.tolist(), step_check_indices)
            else:
                _validate_step_check_tensors(step_check_tensors, deferred_step_check_pin.tolist())
        logger.info(f"MiniMax-H3 inference completed in {time.time() - pipeline_start:.2f}s")
        return timer.fill(
            PipelineOutput(
                video=video,
                audio=audio,
                frame_rate=float(MINIMAX_H3_FPS),
                audio_sample_rate=int(self.audio_vae.config.sampling_rate),
            )
        )


__all__ = ["MiniMaxH3Bf16Sm100U1Pipeline"]
