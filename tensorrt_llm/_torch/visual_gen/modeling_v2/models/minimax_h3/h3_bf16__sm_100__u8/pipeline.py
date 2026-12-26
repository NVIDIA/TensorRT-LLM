# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 SM100 BF16 Ulysses-8 deployment pipeline."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from typing import Optional

import torch
import torch.distributed as dist
from PIL import Image

from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from ..h3_pipeline.pipeline import MiniMaxH3Pipeline
from ..ops.linear import register_h3_to_out_tunable_tactic
from ..ops.vsa import build_h3_vsa_metadata
from ..packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_FPS,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    audio_latent_num_frames,
    build_packed_sequence,
    patchify_video_latents,
    video_latent_num_frames,
)
from ..pipeline import _check_denoise_step, _component_skipped
from .sequence_sharder import build_row_timestep_plan
from .tiled_vae import TiledAutoencoderKLMiniMaxH3U8
from .transformer import H3U8Transformer3DModel
from .vae import (
    _prepare_vae_decoder,
    cleanup_audio_vae_graphs,
    cleanup_vae_caches,
    decode_audio_graphed,
    defer_audio_vae_clone,
    ensure_audio_vae_graph_captured,
    install_fused_audio_vae_activations,
)


class H3BF16SM100U8Pipeline(MiniMaxH3Pipeline):
    """SM100 BF16 Ulysses-8 deployment target for MiniMax-H3.

    Owns the deployment-specific stage mechanisms that diverge from the functional
    ``MiniMaxH3Pipeline``:
    - 49-step sequence-sharded inter-step execution (``H3ShardedStepPlan``);
    - zero-copy NHD P2P + FlashInfer SM100 CuTe-DSL attention & U8 AdaLN/FFN/TunableOp;
    - overlapped pinned CPU latent generation (``prefer_pinned()``);
    - asymmetric wave-overlapped Audio+Video ``VAE8`` decoding (CUDA-graphed Audio VAE);
    - explicit pipeline-owned lifecycle teardown via ``cleanup()``.
    """

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        self._rng_executor: Optional[ThreadPoolExecutor] = None
        self._randn_video_buf: Optional[torch.Tensor] = None
        self._randn_audio_buf: Optional[torch.Tensor] = None
        self._randn_transfer_event: Optional[torch.cuda.Event] = None
        self._video_timesteps_cpu: Optional[list[float]] = None
        self._audio_timesteps_cpu: Optional[list[float]] = None
        super().__init__(pipeline_config)

    def _init_transformer(self) -> None:
        self.transformer = H3U8Transformer3DModel(
            self.pipeline_config.model_configs[PipelineComponent.TRANSFORMER],
            attention_runtime=self.attention_runtime,
        )

    def _load_tensor_parallel_text_encoder(self, checkpoint_dir: str, device: torch.device):
        from .text_encoder_tp import MiniMaxH3TensorParallelTextEncoder

        group = getattr(self, "_text_encoder_group", None)
        tp_size = getattr(self, "text_encoder_tp_size", 1)
        return MiniMaxH3TensorParallelTextEncoder.from_checkpoint(
            checkpoint_dir,
            device=device,
            tp_size=tp_size,
            tp_rank=self.rank,
            tp_group=group,
        )

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list[str | PipelineComponent]] = None,
        **kwargs: object,
    ) -> None:
        skip = list(skip_components or [])
        load_vae = not _component_skipped(skip, PipelineComponent.VAE)
        if load_vae:
            skip.append(PipelineComponent.VAE)
        super().load_standard_components(checkpoint_dir, device, skip_components=skip, **kwargs)
        if load_vae:
            self.vae = TiledAutoencoderKLMiniMaxH3U8.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.VAE,
                torch_dtype=torch.float32,
            ).to(device)
            self.vae.eval()

    def post_load_weights(self) -> None:
        super().post_load_weights()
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
        if self.audio_vae is not None and self.device.type == "cuda":
            replaced = install_fused_audio_vae_activations(self.audio_vae)
            if replaced:
                logger.info(f"MiniMax-H3 audio VAE: fused {replaced} SnakeBeta activation modules")

    def _set_timesteps(self, num_inference_steps: int) -> None:
        super()._set_timesteps(num_inference_steps)
        self._video_timesteps_cpu = self.scheduler.timesteps.detach().cpu().tolist()
        self._audio_timesteps_cpu = self.audio_scheduler.timesteps.detach().cpu().tolist()

    def _release_randn_buffers(self) -> None:
        ev = getattr(self, "_randn_transfer_event", None)
        if ev is not None:
            ev.synchronize()
            self._randn_transfer_event = None
        self._randn_video_buf = None
        self._randn_audio_buf = None

    def _get_rng_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_rng_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-u8-rng")
            self._rng_executor = executor
        return executor

    def cleanup(self) -> None:
        """Release pipeline-owned U8 P2P workspaces, SDPA/VAE caches, graphs, and RNG state."""
        if self.vae is not None:
            if hasattr(self.vae, "cleanup"):
                self.vae.cleanup()
            cleanup_vae_caches(self.vae)
        if self.audio_vae is not None:
            cleanup_audio_vae_graphs(self.audio_vae)
            cleanup_vae_caches(self.audio_vae)
        self._release_randn_buffers()
        executor = getattr(self, "_rng_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)
            self._rng_executor = None
        super().cleanup()

    def _acquire_cpu_randn_buffers(
        self,
        video_shape: tuple[int, ...],
        audio_shape: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        video_rows = patchify_video_latents(video_gpu, self.transformer.config.patch_size)
        return video_rows, audio_rows

    def _decode_audio(self, rows: torch.Tensor, num_audio_latents: int) -> torch.Tensor:
        if self.audio_vae is not None and self.device.type == "cuda":
            return decode_audio_graphed(
                self.audio_vae,
                self.offloader,
                self.device,
                rows,
                num_audio_latents,
            )
        return super()._decode_audio(rows, num_audio_latents)

    def decode_latents(self, latents, decode_fn, extra_latents=None):
        """Overlap Audio VAE decoding asymmetrically behind Video VAE8 waves."""
        vgm = self.pipeline_config.visual_gen_mapping if self._parallel_vae_enabled else None
        decode_ranks = set(vgm.vae_ranks) if self._parallel_vae_enabled and vgm is not None else {0}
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
            and "vae" not in offloaded
            and "audio_vae" not in offloaded
        )
        if not can_overlap:
            return super().decode_latents(latents, decode_fn, extra_latents)

        audio_latents, audio_fn = extra_latents["audio"]
        primary_stream = torch.cuda.current_stream(device)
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
        if not can_asym_audio:
            return super().decode_latents(latents, decode_fn, extra_latents)

        vae_group = vgm.vae_group
        group_rank = dist.get_rank(vae_group)
        audio_owner_group_rank = 0
        audio_src_global_rank = dist.get_global_rank(vae_group, audio_owner_group_rank)
        num_audio_latents = int(audio_latents.shape[0]) // MINIMAX_H3_AUDIO_CHANNELS

        wave_done_event = None
        audio_stream = None
        if group_rank == audio_owner_group_rank:
            audio_stream = self._get_audio_decode_stream(primary_stream.device)
            ensure_audio_vae_graph_captured(
                self.audio_vae,
                self.device,
                audio_latents,
                num_audio_latents,
                stream=audio_stream,
            )
            wave_done_event = torch.cuda.Event()

        overlap_ctx = (
            self.vae.audio_overlap_context(audio_owner_group_rank, wave_done_event)
            if hasattr(self.vae, "audio_overlap_context")
            else nullcontext(None)
        )
        with overlap_ctx as overlap_state:
            video_result = decode_fn(latents)
        wave_event_recorded = bool(overlap_state is not None and overlap_state.wave_event_recorded)

        if group_rank == audio_owner_group_rank:
            assert audio_stream is not None and wave_done_event is not None
            if wave_event_recorded:
                audio_stream.wait_event(wave_done_event)
            else:
                fallback_ready = torch.cuda.Event()
                fallback_ready.record(primary_stream)
                audio_stream.wait_event(fallback_ready)
            audio_latents.record_stream(audio_stream)
            with defer_audio_vae_clone(self.audio_vae), torch.cuda.stream(audio_stream):
                audio_raw = audio_fn(audio_latents)
            audio_done = torch.cuda.Event()
            audio_done.record(audio_stream)
            if isinstance(audio_raw, torch.Tensor) and audio_raw.is_cuda:
                audio_raw.record_stream(primary_stream)
            primary_stream.wait_event(audio_done)
            audio_result = audio_raw.contiguous().clone()
        else:
            num_samples = num_audio_latents * int(self.audio_vae.hop_length)
            audio_result = torch.empty(
                (1, MINIMAX_H3_AUDIO_CHANNELS, num_samples),
                dtype=torch.float32,
                device=self.device,
            )

        dist.broadcast(audio_result, src=audio_src_global_rank, group=vae_group)
        return video_result, audio_result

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
        num_frames = self._validate_request(prompt, height, width, num_frames, frame_rate)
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
        keyframes = self._prepare_keyframes(keyframes, keyframe_anchors, height, width)
        generator = self._request_generator(seed)
        num_latent_frames = video_latent_num_frames(num_frames)
        latent_height = height // self.vae.spatial_compression_ratio
        latent_width = width // self.vae.spatial_compression_ratio
        num_audio_latents = audio_latent_num_frames(num_frames)

        latents_future: Optional[Future[tuple[torch.Tensor, torch.Tensor]]] = None
        can_async_cpu_randn = (
            not keyframes
            and not references
            and self.device.type == "cuda"
            and generator.device.type == "cpu"
        )
        if can_async_cpu_randn:
            latents_future = self._launch_async_cpu_latents(
                num_latent_frames=num_latent_frames,
                latent_height=latent_height,
                latent_width=latent_width,
                num_audio_latents=num_audio_latents,
                generator=generator,
            )

        try:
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
                    keyframes, latent_height, latent_width, generator
                )
            else:
                prompt_embeds, layout, condition_latents, audio_condition_latents = conditioning

            position_ids = layout.position_ids.to(self.device)
            token_tags = layout.token_tags.to(self.device)
            video_indices = layout.video_indices.to(self.device)
            audio_indices = layout.audio_indices.to(self.device)
            text_indices = layout.text_indices.to(self.device)

            self._set_timesteps(num_inference_steps)
            if len(self.scheduler.timesteps) != len(self.audio_scheduler.timesteps):
                raise RuntimeError(
                    "MiniMax-H3 video and audio schedules disagree: "
                    f"{len(self.scheduler.timesteps)} vs {len(self.audio_scheduler.timesteps)} steps."
                )
            v_ts_list = (
                self._video_timesteps_cpu or self.scheduler.timesteps.detach().cpu().tolist()
            )
            a_ts_list = (
                self._audio_timesteps_cpu or self.audio_scheduler.timesteps.detach().cpu().tolist()
            )
            row_timestep_plan_cpu = build_row_timestep_plan(
                layout,
                [
                    (
                        float(vt),
                        float(at),
                        max(float(vt), MINIMAX_H3_KEYFRAME_NOISE_AUG),
                        1.0,
                    )
                    for vt, at in zip(v_ts_list, a_ts_list, strict=True)
                ],
            )
            row_timestep_plan = [
                (unique_ts.to(self.device), ts_idx.to(self.device))
                for unique_ts, ts_idx in row_timestep_plan_cpu
            ]

            if latents_future is not None:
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

            condition_rows = layout.num_condition_video_rows
            condition_prefix = latents[:condition_rows][None]
            audio_condition_rows = layout.num_condition_audio_rows
            audio_condition_prefix = (
                audio_condition_latents[None]
                if audio_condition_latents is not None
                else audio_latents[None, :0]
            )

            adaln_plan = None
            sharded_plan = None
            with self.offloader.context_if_requested("transformer"):
                static_context = self.prepare_transformer_inputs(
                    "prepare_static_context",
                    encoder_hidden_states=prompt_embeds,
                    position_ids=position_ids,
                )
                resolved_static_context = self.resolve_transformer_inputs(static_context)
                if resolved_static_context is not None:
                    self.transformer.attach_layout_info(
                        resolved_static_context,
                        token_tags=token_tags,
                        video_indices=video_indices,
                        audio_indices=audio_indices,
                        text_indices=text_indices,
                        cpu_token_tags=layout.token_tags,
                        cpu_video_indices=layout.video_indices,
                        cpu_audio_indices=layout.audio_indices,
                        cpu_text_indices=layout.text_indices,
                        num_condition_video_rows=condition_rows,
                        timestep_plan=row_timestep_plan,
                        cpu_timestep_plan=row_timestep_plan_cpu,
                    )
                    sharded_plan = self.transformer.prepare_sharded_step_plan(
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
                adaln_plan = self.transformer.prepare_adaln_plan(
                    [unique_timesteps for unique_timesteps, _ in row_timestep_plan]
                )
                if sharded_plan is not None and self.device.type == "cuda":
                    register_h3_to_out_tunable_tactic(
                        sharded_plan.batch_size * sharded_plan.rows_per_rank
                    )
        finally:
            if latents_future is not None:
                latents_future.result()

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
                denoise_video_init, denoise_audio_init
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
                reduced_flags = None
                if step_check_tensors:
                    reduced_flags = torch.stack([f for _, f in step_check_tensors]).to(torch.int32)
                    dist.all_reduce(
                        reduced_flags, op=dist.ReduceOp.SUM, group=sharded_plan.sharder.group
                    )
                generated_latents, gathered_audio = sharded_plan.gather_latents(
                    generated_latents, extra_latents["audio"]
                )
                extra_latents = {**extra_latents, "audio": gathered_audio}
                if reduced_flags is not None:
                    for (step_idx, _), (v_nf, a_nf, v_nz, a_nz) in zip(
                        step_check_tensors, reduced_flags.tolist(), strict=True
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
            used_sharded_interstep = sharded_plan is not None
            adaln_plan = None
            static_context = None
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
        logger.info(f"MiniMax-H3 U8 inference completed in {time.time() - pipeline_start:.2f}s")
        return timer.fill(
            PipelineOutput(
                video=video,
                audio=audio,
                frame_rate=float(MINIMAX_H3_FPS),
                audio_sample_rate=int(self.audio_vae.config.sampling_rate),
            )
        )
