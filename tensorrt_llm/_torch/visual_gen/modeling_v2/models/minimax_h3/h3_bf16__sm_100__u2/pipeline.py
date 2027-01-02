# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin Modeling V2 target for MiniMax-H3 BF16 dense FA4 on 2x SM100 (Ulysses=2, graph-off)."""

from __future__ import annotations

import contextvars
import gc
import math
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.distributed as dist
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

from tensorrt_llm._torch.visual_gen.checkpoints import WeightLoader
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._utils import get_sm_version, prefer_pinned
from tensorrt_llm.logger import logger

from ..components.linear import TensorParallelSubgroup
from ..components.text_encoder import encode_text_tokens
from ..ops.text_attention import text_causal_attention_available
from ..ops.vsa import build_h3_vsa_metadata
from ..packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_FPS,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    audio_latent_num_frames,
    build_row_timestep_plan_batched,
    patchify_video_latents,
    video_latent_num_frames,
)
from ..packing import build_packed_sequence_cached as build_packed_sequence
from ..pipeline import H3PipelineBase, _check_denoise_step, _component_skipped
from ..target_utils import (
    broadcast_tensor_from_rank0,
    coordinate_text_encoder_errors,
    normalize_bf16_sm100_config,
    setup_text_encoder_tp_group,
    single_thread_cpu_ops,
)
from .components.dense_attention import PADDED_ATTENTION
from .components.tiled_vae import (
    TiledAutoencoderKLMiniMaxH3,
    is_adaptive_tile_split_spec,
    resolve_vae_post_profile_defaults,
)
from .components.transformer import (
    MiniMaxH3Transformer3DModel,
    takes_key_padding_mask,
    trunk_attention_for,
)
from .components.vae import (
    _install_audio_vae_fast_path,
    _prepare_vae_decoder,
    decode_audio,
    decode_video,
)
from .ops.graph_off_policy import (
    compile_graph_off,
    compile_transformers_graph_off,
    is_graph_off_config,
    require_graph_off_config,
)
from .runtime_state import U2RuntimeState, u2_runtime_state_context

if TYPE_CHECKING:
    from .text_encoder_tp import MiniMaxH3TensorParallelTextEncoder


def _validate_step_bounds(step_check_tensors: list[tuple[int, torch.Tensor]]) -> None:
    """Validate batched per-step min/max velocity bounds in a single device-to-host readback."""
    if not step_check_tensors:
        return
    check_results = torch.stack([bounds for _, bounds in step_check_tensors]).tolist()
    for (step_idx, _), (v_lo, v_hi, a_lo, a_hi) in zip(
        step_check_tensors, check_results, strict=True
    ):
        if not (math.isfinite(v_lo) and math.isfinite(v_hi)):
            raise RuntimeError(
                f"MiniMax-H3 video velocity is not finite at denoising step {step_idx}; "
                "refusing to emit a corrupt result."
            )
        if v_lo == 0.0 and v_hi == 0.0:
            raise RuntimeError(
                f"MiniMax-H3 video velocity is all zeros at denoising step {step_idx}; "
                "this decodes to a blank output, so the result is rejected."
            )
        if not (math.isfinite(a_lo) and math.isfinite(a_hi)):
            raise RuntimeError(
                f"MiniMax-H3 audio velocity is not finite at denoising step {step_idx}; "
                "refusing to emit a corrupt result."
            )
        if a_lo == 0.0 and a_hi == 0.0:
            raise RuntimeError(
                f"MiniMax-H3 audio velocity is all zeros at denoising step {step_idx}; "
                "this decodes to a blank output, so the result is rejected."
            )


class MiniMaxH3Bf16Sm100U2Pipeline(H3PipelineBase):
    """BF16 SM100/SM103 2-way Ulysses target for MiniMax-H3 (CUDA Graph off, dense FA4).

    Activates SM100-specific fast paths only when running on SM100/SM103 CUDA hardware;
    other architectures (e.g. SM90 or SM120) retain exact stock defaults.
    """

    @staticmethod
    def _normalize_pipeline_config(
        pipeline_config: DiffusionPipelineConfig,
    ) -> DiffusionPipelineConfig:
        return normalize_bf16_sm100_config(pipeline_config, internal_backend="FA4")

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        pipeline_config = self._normalize_pipeline_config(pipeline_config)
        if pipeline_config.cuda_graph.enable or is_graph_off_config(pipeline_config):
            require_graph_off_config(pipeline_config)
        device_obj = torch.device(getattr(pipeline_config, "device", "cuda") or "cuda")
        self.text_encoder_tp_size = int(
            getattr(getattr(pipeline_config, "parallel", None), "text_encoder_tp_size", 1)
        )
        vgm = getattr(pipeline_config, "visual_gen_mapping", None)
        world_size = vgm.world_size if vgm is not None else pipeline_config.mapping.world_size
        local_sm100 = bool(
            device_obj.type == "cuda" and torch.cuda.is_available() and get_sm_version() == 100
        )
        self._runtime_state = U2RuntimeState()
        local_fast_bcast = local_sm100
        local_replicate_refiner = local_sm100
        if world_size > 1 and dist.is_initialized():
            backend = str(dist.get_backend()).lower()
            agree_device = (
                device_obj
                if ("nccl" in backend and device_obj.type == "cuda" and torch.cuda.is_available())
                else torch.device("cpu")
            )
            agree_flags = torch.tensor(
                [
                    1 if local_sm100 else 0,
                    1 if local_fast_bcast else 0,
                    1 if local_replicate_refiner else 0,
                ],
                dtype=torch.int32,
                device=agree_device,
            )
            dist.all_reduce(agree_flags, op=dist.ReduceOp.MIN)
            agreed = [int(val) == 1 for val in agree_flags.tolist()]
            self._is_sm100_target = agreed[0]
            self._use_fast_prompt_bcast = agreed[0] and agreed[1]
            self._replicate_refiner = agreed[0] and agreed[2]
        else:
            self._is_sm100_target = local_sm100
            self._use_fast_prompt_bcast = local_fast_bcast
            self._replicate_refiner = local_replicate_refiner
        if self.text_encoder_tp_size > world_size:
            raise ValueError(
                f"text_encoder_tp_size ({self.text_encoder_tp_size}) exceeds "
                f"world_size ({world_size})."
            )
        if world_size != 1:
            supports_topology = (
                vgm is not None
                and vgm.cfg_size == 1
                and vgm.cp_size == 1
                and vgm.ring_size == 1
                and vgm.attn2d_row_size == 1
                and vgm.attn2d_col_size == 1
                and vgm.ulysses_size * pipeline_config.mapping.tp_size == world_size
            )
            if not supports_topology:
                raise NotImplementedError(
                    "MiniMax-H3 supports tensor parallelism and Ulysses: "
                    "cfg_size=1, ring_size=1, attn2d_size=(1, 1), and "
                    "tp_size * ulysses_size=world_size."
                )
            assert vgm is not None
            if vgm.ulysses_size > 1 and not takes_key_padding_mask(pipeline_config.attention):
                raise NotImplementedError(
                    f"MiniMax-H3 Ulysses requires {PADDED_ATTENTION}. Other attention "
                    "configurations do not support the required packed-row padding mask."
                )
        self._setup_text_encoder_group(world_size)
        self._text_encoder_is_fused = False
        self._text_encoder_checkpoint_dir: str | None = None
        self.workflow = pipeline_config.extra_attrs.get("workflow", "fl2va")
        with u2_runtime_state_context(self._runtime_state):
            super().__init__(pipeline_config)

    def _init_transformer(self) -> None:
        config = self.pipeline_config.primary_model_config
        self.transformer = MiniMaxH3Transformer3DModel(
            config,
            attention_cls=trunk_attention_for(config),
            use_sm100_dit_attn=self._is_sm100_target,
            enable_u2_ce_fastpaths=self._is_sm100_target,
            enable_u2_online_rebal=self._is_sm100_target,
            use_sm100_ffn_down_cute=self._is_sm100_target,
            replicate_refiner=self._replicate_refiner,
            adaln_plan_mode=(
                "bit_exact_time_proj_batch_norm" if self._is_sm100_target else "stock"
            ),
        )

    def _configure_scheduler_shifts(self) -> None:
        if self.scheduler is not None:
            self.scheduler.set_shift(self.VIDEO_SCHEDULER_SHIFT)
        if self.audio_scheduler is not None:
            self.audio_scheduler.set_shift(self.AUDIO_SCHEDULER_SHIFT)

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
            self.vae = TiledAutoencoderKLMiniMaxH3.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.VAE,
                torch_dtype=torch.float32,
            ).to(device)
            self.vae.eval()

    def setup_parallel_vae(self) -> None:
        super().setup_parallel_vae()
        if not self._is_sm100_target or not self._parallel_vae_enabled or self.vae is None:
            return
        vgm = self.pipeline_config.visual_gen_mapping
        if vgm is None or self.rank not in vgm.vae_ranks or vgm.vae_group is None:
            return
        self.vae.configure_parallel(group=vgm.vae_group, rank0_only_output=True)

    @property
    def _uses_tensor_parallel_text_encoder(self) -> bool:
        return self.text_encoder_tp_size > 1

    @property
    def _loads_text_encoder_on_this_rank(self) -> bool:
        return self.rank < self.text_encoder_tp_size

    def _setup_text_encoder_group(self, world_size: int) -> None:
        self._text_encoder_tp_group = setup_text_encoder_tp_group(
            self.text_encoder_tp_size, world_size, self.rank
        )

    def _load_tensor_parallel_text_encoder(
        self,
        checkpoint_dir: str,
        device: torch.device,
    ) -> "MiniMaxH3TensorParallelTextEncoder":
        from .text_encoder_tp import MiniMaxH3TensorParallelTextEncoder

        if not self._loads_text_encoder_on_this_rank:
            raise RuntimeError(
                "MiniMax-H3 tensor-parallel text encoder is loaded only on "
                f"ranks < {self.text_encoder_tp_size}; rank {self.rank} "
                "must receive broadcast prompt embeddings."
            )
        text_encoder_mapping = TensorParallelSubgroup(
            self.text_encoder_tp_size, self.rank, self._text_encoder_tp_group
        )
        text_encoder = MiniMaxH3TensorParallelTextEncoder.from_pretrained_config(
            checkpoint_dir, text_encoder_mapping, device
        )
        prefetch = self.text_encoder_tp_size == self.world_size
        weights = WeightLoader(components=PipelineComponent.TEXT_ENCODER).load_weights(
            checkpoint_dir, text_encoder_mapping, prefetch=prefetch
        )
        text_encoder.load_weights(weights)
        return text_encoder.eval()

    def _load_text_encoder(self, checkpoint_dir, device, offloaded):
        self._text_encoder_checkpoint_dir = checkpoint_dir
        self._text_encoder_is_fused = False
        if not self._loads_text_encoder_on_this_rank:
            logger.info("MiniMax-H3 rank %d receives prompt embeddings from rank 0", self.rank)
            return None
        if self._uses_tensor_parallel_text_encoder:
            self._text_encoder_is_fused = True
            return self._load_tensor_parallel_text_encoder(checkpoint_dir, device)
        if (
            self._is_sm100_target
            and device.type == "cuda"
            and self.workflow != "ref2va"
            and "text_encoder" not in offloaded
            and text_causal_attention_available()
        ):
            logger.info(
                "MiniMax-H3 loading fused 50-layer text-only encoder at tp_size=1 "
                "(replaces 64-layer HF Qwen3-VL for text-only prompts, saving ~15 GiB VRAM)"
            )
            self._text_encoder_is_fused = True
            return self._load_tensor_parallel_text_encoder(checkpoint_dir, device)
        return super()._load_text_encoder(checkpoint_dir, device, offloaded)

    def _encode_text_tokens(
        self, token_ids: list[int], vision_inputs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if self._uses_tensor_parallel_text_encoder:
            input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
            if vision_inputs:
                raise NotImplementedError(
                    "MiniMax-H3 tensor-parallel text encoder currently supports "
                    "text-only prompts; set text_encoder_tp_size=1 for requests "
                    "with Qwen3-VL vision inputs."
                )
            with self.offloader.context_if_requested("text_encoder"):
                return self.text_encoder.encode(input_ids).to(device=self.device, dtype=self.dtype)
        if getattr(self, "_text_encoder_is_fused", False):
            if vision_inputs:
                checkpoint_dir = getattr(self, "_text_encoder_checkpoint_dir", None)
                if checkpoint_dir is None:
                    raise RuntimeError(
                        "MiniMax-H3 fused text encoder cannot fall back to vision inputs "
                        "without a checkpoint directory."
                    )
                logger.info(
                    "MiniMax-H3 swapping fused 50-layer text encoder to HF Qwen3-VL "
                    "for vision-conditioned request."
                )
                old_encoder = self.text_encoder
                candidate = None
                try:
                    if old_encoder is not None:
                        old_encoder.to("cpu")
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    candidate = super()._load_text_encoder(
                        checkpoint_dir,
                        self.device,
                        self.offloader.requested_components(),
                    )
                    embeds = encode_text_tokens(
                        candidate,
                        self.processor,
                        token_ids,
                        vision_inputs,
                        device=self.device,
                        dtype=self.dtype,
                        offloader=self.offloader,
                    )
                    self.text_encoder = candidate
                    self._text_encoder_is_fused = False
                except BaseException as error:
                    candidate = None
                    self.offloader.release_call_traceback(error)
                    gc.collect()
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    if (
                        old_encoder is not None
                        and "text_encoder" not in self.offloader.requested_components()
                        and self.text_encoder is old_encoder
                    ):
                        old_encoder.to(self.device)
                    raise
                return embeds
            input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
            with self.offloader.context_if_requested("text_encoder"):
                return self.text_encoder.encode(input_ids).to(device=self.device, dtype=self.dtype)
        return super()._encode_text_tokens(token_ids, vision_inputs)

    @contextmanager
    def _coordinate_text_encoder_errors(self) -> Iterator[None]:
        with coordinate_text_encoder_errors(
            world_size=self.world_size, rank=self.rank, device=self.device
        ):
            yield

    def _broadcast_tensor_from_rank0(
        self,
        tensor: torch.Tensor | None,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return broadcast_tensor_from_rank0(tensor, rank=self.rank, device=self.device, dtype=dtype)

    def _encode_prompt(
        self,
        prompt: str,
        keyframes: list[Image.Image],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._uses_tensor_parallel_text_encoder and keyframes:
            raise NotImplementedError(
                "MiniMax-H3 tensor-parallel text encoder currently supports "
                "text-only prompts; set text_encoder_tp_size=1 for keyframe requests."
            )
        if self.world_size == 1:
            return self._encode_prompt_local(prompt, keyframes)

        prompt_embeds: torch.Tensor | None = None
        text_token_tags: torch.Tensor | None = None
        use_fast_bcast = bool(
            getattr(self, "_use_fast_prompt_bcast", self._is_sm100_target)
            and self._is_sm100_target
            and dist.is_initialized()
        )

        if use_fast_bcast and not self._uses_tensor_parallel_text_encoder:
            meta = torch.zeros(16, dtype=torch.long, device=self.device)
            local_error: Exception | None = None
            if self.rank == 0:
                try:
                    prompt_embeds, text_token_tags = self._encode_prompt_local(prompt, keyframes)
                except Exception as error:
                    local_error = error
                    meta[15] = self.rank + 1
            return self._broadcast_prompt_pair_from_rank0(
                prompt_embeds,
                text_token_tags,
                meta=meta,
                rank0_error=local_error,
            )

        with self._coordinate_text_encoder_errors():
            if self._loads_text_encoder_on_this_rank:
                prompt_embeds, text_token_tags = self._encode_prompt_local(prompt, keyframes)

        if use_fast_bcast:
            return self._broadcast_prompt_pair_from_rank0(prompt_embeds, text_token_tags)

        prompt_embeds = self._broadcast_tensor_from_rank0(prompt_embeds, dtype=self.dtype)
        text_token_tags = self._broadcast_tensor_from_rank0(text_token_tags, dtype=torch.long)
        return prompt_embeds, text_token_tags.cpu()

    def _broadcast_prompt_pair_from_rank0(
        self,
        prompt_embeds: torch.Tensor | None,
        text_token_tags: torch.Tensor | None,
        *,
        meta: torch.Tensor | None = None,
        rank0_error: Exception | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Broadcast (prompt_embeds, text_token_tags) with a single fused error+shape header."""
        if meta is None:
            meta = torch.zeros(16, dtype=torch.long, device=self.device)
        tags_cpu: torch.Tensor | None = None
        tags_dev: torch.Tensor | None = None
        if self.rank == 0 and rank0_error is None:
            if prompt_embeds is None or text_token_tags is None:
                rank0_error = ValueError(
                    "rank 0 prompt_embeds and text_token_tags are required for broadcast."
                )
                meta[15] = self.rank + 1
            else:
                prompt_embeds = prompt_embeds.to(device=self.device, dtype=self.dtype).contiguous()
                tags_cpu = (
                    text_token_tags.contiguous()
                    if text_token_tags.device.type == "cpu" and text_token_tags.dtype == torch.long
                    else text_token_tags.to(device="cpu", dtype=torch.long).contiguous()
                )
                tags_dev = tags_cpu.to(device=self.device, non_blocking=False)
                meta_host = [0] * 16
                meta_host[0] = prompt_embeds.ndim
                for idx, dim in enumerate(prompt_embeds.shape):
                    meta_host[1 + idx] = int(dim)
                meta_host[8] = tags_dev.ndim
                for idx, dim in enumerate(tags_dev.shape):
                    meta_host[9 + idx] = int(dim)
                meta_host[15] = 0
                meta.copy_(torch.tensor(meta_host, dtype=torch.long, device=self.device))

        dist.broadcast(meta, src=0)
        meta_cpu = meta.tolist()
        failed_rank_id = int(meta_cpu[15]) - 1
        if failed_rank_id >= 0:
            message = f"MiniMax-H3 text encoding failed on rank {failed_rank_id}"
            if rank0_error is not None:
                message += f": {rank0_error}"
            raise RuntimeError(message) from rank0_error

        e_ndim = int(meta_cpu[0])
        e_shape = tuple(int(v) for v in meta_cpu[1 : 1 + e_ndim])
        t_ndim = int(meta_cpu[8])
        t_shape = tuple(int(v) for v in meta_cpu[9 : 9 + t_ndim])
        if self.rank != 0:
            prompt_embeds = torch.empty(e_shape, dtype=self.dtype, device=self.device)
            tags_dev = torch.empty(t_shape, dtype=torch.long, device=self.device)
        assert prompt_embeds is not None and tags_dev is not None
        dist.broadcast(prompt_embeds, src=0)
        dist.broadcast(tags_dev, src=0)
        if self.rank == 0 and tags_cpu is not None:
            return prompt_embeds, tags_cpu
        return prompt_embeds, tags_dev.cpu()

    def _cuda_device(self) -> torch.device:
        if self.device.type == "cuda" and self.device.index is None and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return self.device

    def _copy_to_device_reusable_pinned(
        self,
        cache_key: str,
        cpu_tensor: torch.Tensor,
        *,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> torch.Tensor:
        """Copy a small CPU tensor to CUDA via a cached pinned staging buffer."""
        if self.device.type != "cuda" or cpu_tensor.numel() == 0:
            return cpu_tensor.to(self.device)
        cache = getattr(self, "_pinned_staging", None)
        if cache is None:
            cache = {}
            self._pinned_staging = cache
        staged = cache.get(cache_key)
        if (
            staged is None
            or staged.dtype != cpu_tensor.dtype
            or staged.numel() < cpu_tensor.numel()
        ):
            with torch.inference_mode(False), torch.no_grad():
                staged = torch.empty(
                    (cpu_tensor.numel(),), dtype=cpu_tensor.dtype, pin_memory=prefer_pinned()
                )
            cache[cache_key] = staged
        view = staged[: cpu_tensor.numel()].view(cpu_tensor.shape)
        view.copy_(cpu_tensor)
        ctx = torch.cuda.stream(stream) if stream is not None else nullcontext()
        with ctx:
            return view.to(self.device, non_blocking=True)

    def _get_audio_decode_stream(self, device: torch.device | None = None) -> torch.cuda.Stream:
        target_device = device if device is not None else self._cuda_device()
        stream = getattr(self, "_audio_decode_stream", None)
        if stream is None or stream.device != target_device:
            stream = torch.cuda.Stream(device=target_device)
            self._audio_decode_stream = stream
        return stream

    def _get_audio_meta_bufs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return reusable (pinned_cpu, gpu) 8xint64 metadata buffers for Audio VAE transfer."""
        target_device = self._cuda_device()
        cached = getattr(self, "_audio_meta_bufs", None)
        if cached is not None and cached[1].device == target_device:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            meta_cpu = torch.empty(
                (8,),
                dtype=torch.int64,
                pin_memory=(target_device.type == "cuda" and prefer_pinned()),
            )
            meta_gpu = torch.empty((8,), dtype=torch.int64, device=target_device)
        cached = (meta_cpu, meta_gpu)
        self._audio_meta_bufs = cached
        return cached

    def _mark_audio_vae_warmed(
        self, audio_latent_spec: Optional[tuple[tuple[int, ...], torch.dtype]]
    ) -> None:
        self._audio_vae_warmed = True
        if audio_latent_spec is not None:
            warmed = getattr(self, "_warmed_audio_specs", None)
            if warmed is None:
                warmed = set()
                self._warmed_audio_specs = warmed
            warmed.add(audio_latent_spec)

    def _extract_denoise_speed_ratio(self) -> tuple[Optional[float], str]:
        """Extract bit-identical ``speed_R0 / speed_R1`` from denoise telemetry (zero collectives)."""
        transformer = getattr(self, "transformer", None)
        if transformer is not None:
            rebal = getattr(transformer, "_online_rebal", None)
            current_split = getattr(rebal, "current_split", None)
            if callable(current_split):
                try:
                    split = current_split()
                    if isinstance(split, (tuple, list)) and len(split) == 2:
                        m0, m1 = split
                        if int(m0) > 0 and int(m1) > 0:
                            lvl = getattr(rebal, "level", 0)
                            return float(m0) / float(m1), f"online_rebal_L{lvl}"
                except (ValueError, RuntimeError):
                    pass
        return None, ""

    def _resolve_audio_vae_host_rank(self, denoise_ratio: Optional[float]) -> int:
        """Resolve bit-identical Audio VAE host rank (deployed profile ``b5_r0_adapt`` -> rank 0)."""
        del denoise_ratio
        _, prof_audio = resolve_vae_post_profile_defaults()
        return 0 if (prof_audio or "0").strip().lower() in ("0", "rank0") else 1

    def _prewarm_audio_vae_decoder(self) -> list[tuple[tuple[int, ...], torch.dtype]]:
        """Pre-warm ``audio_vae.decoder`` on any parallel-VAE rank that did not host Audio in warmup."""
        offloaded = self.offloader.requested_components() if hasattr(self, "offloader") else set()
        if (
            not self._parallel_vae_enabled
            or self.audio_vae is None
            or self.device.type != "cuda"
            or not torch.cuda.is_available()
            or "audio_vae" in offloaded
        ):
            self._audio_prewarm_done = True
            self._warmup_audio_specs = {}
            return []

        vgm = self.pipeline_config.visual_gen_mapping
        if self.rank not in set(vgm.vae_ranks):
            self._audio_prewarm_done = True
            self._warmup_audio_specs = {}
            return []

        captured = dict(getattr(self, "_warmup_audio_specs", None) or {})
        warmed_specs: set[tuple[tuple[int, ...], torch.dtype]] = set(
            getattr(self, "_warmed_audio_specs", None) or set()
        )
        self._warmup_audio_specs = {}
        self._audio_prewarm_done = True

        if not captured and not getattr(self, "_audio_vae_warmed", False):
            last_spec = getattr(self, "_last_audio_latent_spec", None)
            if last_spec is not None:
                shape, dtype = last_spec
                n_aud = max(1, int(shape[0]) // int(MINIMAX_H3_AUDIO_CHANNELS))
                captured[last_spec] = lambda rows, _n=n_aud: self._decode_audio(rows, _n)
            else:
                default_frames = int(self.default_warmup_num_frames[0])
                n_aud = int(audio_latent_num_frames(default_frames))
                aud_ch = int(
                    getattr(getattr(self.audio_vae, "config", None), "latent_channels", 64)
                )
                fb_spec = ((n_aud * int(MINIMAX_H3_AUDIO_CHANNELS), aud_ch), torch.float32)
                captured[fb_spec] = lambda rows, _n=n_aud: self._decode_audio(rows, _n)

        missing = [(spec, fn) for spec, fn in captured.items() if spec not in warmed_specs]
        if not missing:
            return []

        target_device = self._cuda_device()
        audio_stream = self._get_audio_decode_stream(self.device)
        warmed_out: list[tuple[tuple[int, ...], torch.dtype]] = []
        with (
            torch.cuda.device(target_device),
            torch.inference_mode(),
            torch.autocast(device_type=target_device.type, enabled=False),
            torch.cuda.stream(audio_stream),
        ):
            for (shape, dtype), audio_fn in missing:
                dummy_audio = torch.zeros(shape, device=target_device, dtype=dtype)
                raw_audio = audio_fn(dummy_audio)
                if isinstance(raw_audio, torch.Tensor):
                    _ = raw_audio.to(device=target_device, dtype=torch.float32).contiguous()
                del dummy_audio, raw_audio
                warmed_specs.add((shape, dtype))
                warmed_out.append((shape, dtype))
        audio_stream.synchronize()
        self._warmed_audio_specs = warmed_specs
        self._audio_vae_warmed = True
        self._vae_overlap_warmed = True
        return warmed_out

    def post_load_weights(self) -> None:
        with u2_runtime_state_context(self._runtime_state):
            prepared_vae = None
            if self._is_sm100_target and self.vae is not None and self.device.type == "cuda":
                _prepare_vae_decoder(
                    self.vae,
                    compute_dtype=torch.float16,
                    attn_backend="cute_1cta_pers_v2_deg3_prescaled",
                    use_cute_norm=True,
                )
                prepared_vae = self.vae
                self.vae = None
            try:
                super().post_load_weights()
            finally:
                if prepared_vae is not None:
                    self.vae = prepared_vae
            if self.transformer is not None:
                for module in self.transformer.modules():
                    if hasattr(module, "refresh_qk_norm_policy"):
                        module.refresh_qk_norm_policy()
                if self._is_sm100_target and hasattr(self.transformer, "configure_u2_asymmetry"):
                    self.transformer.configure_u2_asymmetry(device=self.device)
            if self._is_sm100_target:
                if (
                    getattr(self, "_parallel_vae_enabled", False)
                    and self.vae is not None
                    and getattr(self.vae, "tile_parallel_group", None) is not None
                    and not getattr(self.vae, "rank0_only_output", False)
                ):
                    self.vae.configure_parallel(
                        group=self.vae.tile_parallel_group,
                        rank0_only_output=True,
                    )
                if self.audio_vae is not None:
                    _install_audio_vae_fast_path(self.audio_vae, fast_depthwise=True)

    def torch_compile(self) -> None:
        with u2_runtime_state_context(self._runtime_state):
            self._torch_compile_impl()

    def _torch_compile_impl(self) -> None:
        if not self._is_sm100_target or not is_graph_off_config(self.pipeline_config):
            super().torch_compile()
            return
        compile_transformers_graph_off(self)
        if self.vae is not None:
            tc_config = self.pipeline_config.torch_compile
            blocks = self.vae.decoder.transformer_blocks
            logger.info(
                f"torch.compile: vae.decoder.transformer_blocks ({len(blocks)} blocks, mode=default)"
            )
            self.vae.decoder.transformer_blocks = torch.nn.ModuleList(
                compile_graph_off(block, dynamic=None, fullgraph=tc_config.enable_fullgraph)
                for block in blocks
            )

    def warmup(self) -> None:
        with u2_runtime_state_context(self._runtime_state):
            self._warmup_impl()

    def _warmup_impl(self) -> None:
        super().warmup()
        if not self._is_sm100_target:
            return
        text_encoder = getattr(self, "text_encoder", None)
        if text_encoder is not None and hasattr(text_encoder, "prewarm_for_serving"):
            text_encoder.prewarm_for_serving()
        vgm = self.pipeline_config.visual_gen_mapping if self._parallel_vae_enabled else None
        if (
            self._parallel_vae_enabled
            and self.vae is not None
            and self.device.type == "cuda"
            and is_adaptive_tile_split_spec()
            and hasattr(self.vae, "prewarm_adaptive_tile_counts")
        ):
            warmed_b = self.vae.prewarm_adaptive_tile_counts((13, 14, 15))
            if warmed_b:
                logger.info(
                    f"MiniMax-H3 adaptive VAE prewarm (rank={self.rank}): "
                    f"compiled missing tile counts {warmed_b}"
                )
        warmed_audio = self._prewarm_audio_vae_decoder()
        if warmed_audio:
            logger.info(
                f"MiniMax-H3 adaptive Audio VAE prewarm (rank={self.rank}): "
                f"compiled missing audio latent specs {warmed_audio}"
            )
        if self.vae is not None and hasattr(self.vae, "reset_w8_adaptive_state"):
            self.vae.reset_w8_adaptive_state()
        if (
            self._parallel_vae_enabled
            and vgm is not None
            and vgm.vae_group is not None
            and self.rank in set(vgm.vae_ranks)
            and dist.is_available()
            and dist.is_initialized()
        ):
            dist.barrier(group=vgm.vae_group)
        gc.collect()

    def _decode_video(
        self,
        rows: torch.Tensor,
        num_condition_rows: int,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
    ) -> torch.Tensor:
        with u2_runtime_state_context(self._runtime_state):
            callback = getattr(self, "_pending_on_allreduce_done", None)
            try:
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
                    on_allreduce_done=callback,
                )
            finally:
                self._pending_on_allreduce_done = None

    def _decode_audio(
        self,
        rows: torch.Tensor,
        num_audio_latents: int,
    ) -> torch.Tensor:
        with u2_runtime_state_context(self._runtime_state):
            return decode_audio(
                self.audio_vae, self.offloader, self.device, rows, num_audio_latents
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
        with u2_runtime_state_context(self._runtime_state):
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
        if not self._is_sm100_target or output_type == "latent":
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

        with single_thread_cpu_ops(self.world_size > 1):
            can_overlap_randn = (
                not keyframes
                and not references
                and getattr(self, "workflow", "fl2va") != "ref2va"
                and self.device.type == "cuda"
            )
            randn_result: list[tuple[torch.Tensor, torch.Tensor]] = []
            randn_exc: list[BaseException] = []
            randn_thread: Optional[threading.Thread] = None
            if can_overlap_randn:
                vae_latent_channels = int(self.vae.config.latent_channels)
                audio_latent_channels = int(self.audio_vae.config.latent_channels)
                cpu_device = torch.device("cpu")

                def _draw_cpu_latents() -> None:
                    try:
                        vid_cpu = randn_tensor(
                            (
                                1,
                                vae_latent_channels,
                                num_latent_frames,
                                latent_height,
                                latent_width,
                            ),
                            generator=generator,
                            device=cpu_device,
                            dtype=torch.float32,
                        )
                        audio_rows_cpu = randn_tensor(
                            (num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS, audio_latent_channels),
                            generator=generator,
                            device=cpu_device,
                            dtype=torch.float32,
                        )
                        randn_result.append((vid_cpu, audio_rows_cpu))
                    except BaseException as exc:  # noqa: BLE001
                        randn_exc.append(exc)

                randn_thread = threading.Thread(
                    target=contextvars.copy_context().run,
                    args=(_draw_cpu_latents,),
                    name="h3-pre-randn-overlap",
                    daemon=True,
                )
                randn_thread.start()

            try:
                conditioning = (
                    None
                    if can_overlap_randn
                    else self._reference_conditioning(
                        references, prompt, height, width, num_frames, keyframes, generator
                    )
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
                    condition_latents = (
                        None
                        if can_overlap_randn
                        else self._encode_keyframes(
                            keyframes, latent_height, latent_width, generator
                        )
                    )
                else:
                    prompt_embeds, layout, condition_latents, audio_condition_latents = conditioning
                position_ids = layout.position_ids.to(self.device)
                token_tags = layout.token_tags.to(self.device)
                video_indices = layout.video_indices.to(self.device)
                audio_indices = layout.audio_indices.to(self.device)
                text_indices = layout.text_indices.to(self.device)
            finally:
                if randn_thread is not None:
                    randn_thread.join()

            if randn_thread is not None:
                if randn_exc:
                    raise randn_exc[0]
                vid_cpu, audio_rows_cpu = randn_result[0]
                latents = patchify_video_latents(
                    vid_cpu.to(self.device),
                    self.transformer.config.patch_size,
                )
                audio_latents = audio_rows_cpu.to(self.device)
            else:
                latents, audio_latents = self._prepare_latents(
                    num_latent_frames=num_latent_frames,
                    latent_height=latent_height,
                    latent_width=latent_width,
                    num_audio_latents=num_audio_latents,
                    generator=generator,
                    condition_latents=condition_latents,
                )

            self._set_timesteps(num_inference_steps)
            if len(self.scheduler.timesteps) != len(self.audio_scheduler.timesteps):
                raise RuntimeError(
                    "MiniMax-H3 video and audio schedules disagree: "
                    f"{len(self.scheduler.timesteps)} vs "
                    f"{len(self.audio_scheduler.timesteps)} steps."
                )
            cond_video_timesteps = [
                max(float(video_timestep), MINIMAX_H3_KEYFRAME_NOISE_AUG)
                for video_timestep in self.scheduler.timesteps.tolist()
            ]
            (
                row_timestep_plan_cpu,
                all_unique_cpu,
                unique_counts,
                pattern_table_cpu,
                step_pattern_ids,
            ) = build_row_timestep_plan_batched(
                layout,
                self.scheduler.timesteps,
                self.audio_scheduler.timesteps,
                cond_video_timesteps,
                1.0,
            )
            all_unique_dev = self._copy_to_device_reusable_pinned("adaln_unique_ts", all_unique_cpu)
            pattern_table_dev = self._copy_to_device_reusable_pinned(
                "adaln_pattern_table", pattern_table_cpu
            )
            dev_unique_views = all_unique_dev.split(unique_counts) if unique_counts else ()
            dev_pattern_views = [
                pattern_table_dev[idx] for idx in range(pattern_table_dev.shape[0])
            ]
            row_timestep_plan = [
                (dev_unique_views[step], dev_pattern_views[pid])
                for step, pid in enumerate(step_pattern_ids)
            ]

            attach_layout_info = getattr(self.transformer, "attach_layout_info", None)
            prepare_adaln_plan = getattr(self.transformer, "prepare_adaln_plan", None)
            adaln_plan = None
            with self.offloader.context_if_requested("transformer"):
                static_context = self.prepare_transformer_inputs(
                    "prepare_static_context",
                    encoder_hidden_states=prompt_embeds,
                    position_ids=position_ids,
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
                        cpu_timestep_plan=row_timestep_plan_cpu,
                    )
                if prepare_adaln_plan is not None:
                    adaln_plan = prepare_adaln_plan(
                        [unique_timesteps for unique_timesteps, _ in row_timestep_plan],
                        all_unique_timesteps=all_unique_dev,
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
            transformer_kwargs: dict[str, Any] = dict(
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
            if self.device.type == "cuda" and video_gen.numel() > 0 and audio_gen.numel() > 0:
                v_lo, v_hi = torch.aminmax(video_gen)
                a_lo, a_hi = torch.aminmax(audio_gen)
                step_check_tensors.append(
                    (index, torch.stack([v_lo.float(), v_hi.float(), a_lo.float(), a_hi.float()]))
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
        _validate_step_bounds(step_check_tensors)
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

    def _decode_video_with_audio_overlap(
        self,
        latents: torch.Tensor,
        decode_fn,
        audio_latents: torch.Tensor,
        audio_fn,
        *,
        cast_fp32: bool,
        thread_name: str,
    ) -> tuple[Any, Any, list[BaseException]]:
        """Overlap Audio VAE decoding on a secondary CUDA stream behind Video VAE decoding."""
        primary_stream = torch.cuda.current_stream(self.device)
        audio_stream = self._get_audio_decode_stream(self.device)

        denoise_done = torch.cuda.Event()
        denoise_done.record(primary_stream)
        audio_stream.wait_event(denoise_done)
        if isinstance(audio_latents, torch.Tensor) and audio_latents.is_cuda:
            audio_latents.record_stream(audio_stream)

        audio_done = torch.cuda.Event()
        audio_launched = False
        audio_result: Any = None
        audio_exc: list[BaseException] = []
        audio_thread: Optional[threading.Thread] = None
        in_inference = torch.is_inference_mode_enabled()
        allow_thread = bool(getattr(self, "_vae_overlap_warmed", False))

        def _run_audio_body() -> None:
            nonlocal audio_result
            grad_ctx = torch.inference_mode() if in_inference else torch.no_grad()
            try:
                with (
                    torch.cuda.device(self.device),
                    grad_ctx,
                    torch.autocast(device_type=self.device.type, enabled=False),
                    torch.cuda.stream(audio_stream),
                ):
                    raw_audio = audio_fn(audio_latents)
                    if cast_fp32 and isinstance(raw_audio, torch.Tensor):
                        audio_result = raw_audio.to(
                            device=self.device, dtype=torch.float32
                        ).contiguous()
                    else:
                        audio_result = raw_audio
            except BaseException as exc:  # noqa: BLE001
                if exc.__traceback__ is not None:
                    traceback.clear_frames(exc.__traceback__)
                audio_exc.append(exc)
            finally:
                with torch.cuda.device(self.device):
                    audio_done.record(audio_stream)

        def _on_allreduce_done() -> None:
            nonlocal audio_launched, audio_thread
            if audio_launched:
                return
            audio_launched = True
            if allow_thread:
                audio_thread = threading.Thread(
                    target=contextvars.copy_context().run,
                    args=(_run_audio_body,),
                    name=thread_name,
                    daemon=True,
                )
                audio_thread.start()
            else:
                _run_audio_body()

        prev_cb = getattr(self, "_pending_on_allreduce_done", None)
        self._pending_on_allreduce_done = _on_allreduce_done
        try:
            video_result = decode_fn(latents)
        finally:
            self._pending_on_allreduce_done = prev_cb
            if audio_thread is not None:
                audio_thread.join()

        if not audio_launched:
            audio_launched = True
            _run_audio_body()

        primary_stream.wait_event(audio_done)
        if not audio_exc and isinstance(audio_result, torch.Tensor) and audio_result.is_cuda:
            audio_result.record_stream(primary_stream)
        return video_result, audio_result, audio_exc

    def decode_latents(
        self,
        latents: torch.Tensor,
        decode_fn,
        extra_latents=None,
    ):
        """Overlap Audio VAE decoding on Rank 0, Rank 1, or auto-selected faster rank."""
        with u2_runtime_state_context(self._runtime_state):
            return self._decode_latents_impl(latents, decode_fn, extra_latents=extra_latents)

    def _decode_latents_impl(
        self,
        latents: torch.Tensor,
        decode_fn,
        extra_latents=None,
    ):
        if not self._is_sm100_target:
            return super().decode_latents(latents, decode_fn, extra_latents)

        if self._parallel_vae_enabled:
            vgm = self.pipeline_config.visual_gen_mapping
            decode_ranks = set(vgm.vae_ranks)
        else:
            vgm = None
            decode_ranks = {0}

        if self.rank not in decode_ranks:
            n_results = 1 + (len(extra_latents) if extra_latents else 0)
            return (None,) * n_results if n_results > 1 else None

        is_audio_only_extra = (
            extra_latents is not None and len(extra_latents) == 1 and "audio" in extra_latents
        )
        audio_latent_spec: Optional[tuple[tuple[int, ...], torch.dtype]] = None
        if is_audio_only_extra:
            aud_lat, aud_fn = extra_latents["audio"]
            if isinstance(aud_lat, torch.Tensor):
                audio_latent_spec = (tuple(aud_lat.shape), aud_lat.dtype)
                self._last_audio_latent_spec = audio_latent_spec
                if not getattr(self, "_audio_prewarm_done", False):
                    specs = getattr(self, "_warmup_audio_specs", None)
                    if specs is None:
                        specs = {}
                        self._warmup_audio_specs = specs
                    specs[audio_latent_spec] = aud_fn

        offloaded = self.offloader.requested_components() if hasattr(self, "offloader") else set()
        denoise_ratio, telem_src = self._extract_denoise_speed_ratio()
        resolved_audio_rank = (
            self._resolve_audio_vae_host_rank(denoise_ratio) if is_audio_only_extra else None
        )
        if self.vae is not None and hasattr(self.vae, "set_w8_post_context"):
            self.vae.set_w8_post_context(
                denoise_speed_ratio=denoise_ratio,
                audio_rank=resolved_audio_rank,
                telemetry_source=telem_src,
            )
        self.last_audio_vae_host_rank = resolved_audio_rank

        can_offload_audio_to_peer = (
            self._parallel_vae_enabled
            and vgm is not None
            and is_audio_only_extra
            and len(vgm.vae_ranks) >= 2
            and vgm.vae_ranks[0] == 0
            and vgm.vae_group is not None
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and "vae" not in offloaded
            and "audio_vae" not in offloaded
            and self.audio_vae is not None
            and resolved_audio_rank == 1
        )
        if can_offload_audio_to_peer:
            assert vgm is not None and vgm.vae_group is not None
            audio_rank = dist.get_global_rank(vgm.vae_group, 1)
            rank0_global = dist.get_global_rank(vgm.vae_group, 0)
            if self.rank == rank0_global:
                _, meta = self._get_audio_meta_bufs()
                video_result = decode_fn(latents)
                for req in dist.batch_isend_irecv(
                    [dist.P2POp(dist.irecv, meta, audio_rank, group=vgm.vae_group)]
                ):
                    req.wait()
                meta_cpu = meta.tolist()
                ndim = int(meta_cpu[0])
                if ndim < 0:
                    raise RuntimeError(f"Peer rank {audio_rank} failed during Audio VAE decode.")
                shape = tuple(int(meta_cpu[1 + k]) for k in range(ndim))
                audio_result = torch.empty(shape, dtype=torch.float32, device=self.device)
                if audio_result.numel() > 0:
                    for req in dist.batch_isend_irecv(
                        [dist.P2POp(dist.irecv, audio_result, audio_rank, group=vgm.vae_group)]
                    ):
                        req.wait()
                return video_result, audio_result

            if self.rank != audio_rank:
                return decode_fn(latents), None

            audio_latents, audio_fn = extra_latents["audio"]
            meta_cpu_buf, meta_gpu_buf = self._get_audio_meta_bufs()
            video_result, audio_result, audio_exc = self._decode_video_with_audio_overlap(
                latents,
                decode_fn,
                audio_latents,
                audio_fn,
                cast_fp32=True,
                thread_name="h3-audio-vae-overlap-r1",
            )
            if audio_exc:
                meta_cpu_buf.fill_(-1)
                meta_gpu_buf.copy_(meta_cpu_buf, non_blocking=True)
                for req in dist.batch_isend_irecv(
                    [dist.P2POp(dist.isend, meta_gpu_buf, rank0_global, group=vgm.vae_group)]
                ):
                    req.wait()
                raise audio_exc[0]

            self._vae_overlap_warmed = True
            self._mark_audio_vae_warmed(audio_latent_spec)
            assert isinstance(audio_result, torch.Tensor)
            if audio_result.ndim > 7:
                raise ValueError(f"Unsupported audio tensor ndim={audio_result.ndim} > 7")
            meta_cpu_buf.zero_()
            meta_cpu_buf[0] = audio_result.ndim
            for k, dim_sz in enumerate(audio_result.shape):
                meta_cpu_buf[1 + k] = int(dim_sz)
            meta_gpu_buf.copy_(meta_cpu_buf, non_blocking=True)
            for req in dist.batch_isend_irecv(
                [dist.P2POp(dist.isend, meta_gpu_buf, rank0_global, group=vgm.vae_group)]
            ):
                req.wait()
            if audio_result.numel() > 0:
                for req in dist.batch_isend_irecv(
                    [dist.P2POp(dist.isend, audio_result, rank0_global, group=vgm.vae_group)]
                ):
                    req.wait()
            return video_result, None

        if self._parallel_vae_enabled and self.rank != 0 and is_audio_only_extra:
            return decode_fn(latents), None

        can_overlap = (
            is_audio_only_extra
            and self.rank == 0
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and "vae" not in offloaded
            and "audio_vae" not in offloaded
        )
        if not can_overlap:
            out = super().decode_latents(latents, decode_fn, extra_latents)
            if is_audio_only_extra and self.rank == 0:
                self._mark_audio_vae_warmed(audio_latent_spec)
            return out

        audio_latents, audio_fn = extra_latents["audio"]
        video_result, audio_result, audio_exc = self._decode_video_with_audio_overlap(
            latents,
            decode_fn,
            audio_latents,
            audio_fn,
            cast_fp32=False,
            thread_name="h3-audio-vae-overlap",
        )
        if audio_exc:
            raise audio_exc[0]
        self._vae_overlap_warmed = True
        self._mark_audio_vae_warmed(audio_latent_spec)
        return video_result, audio_result

    def _clear_u2_runtime_caches(self, *, preserve_topology: bool = False) -> None:
        self._audio_meta_bufs = None
        self._audio_decode_stream = None
        self._adaln_overlap_stream = None
        self._warmup_audio_specs = None
        if not preserve_topology:
            pinned_staging = getattr(self, "_pinned_staging", None)
            if pinned_staging is not None:
                pinned_staging.clear()
        if getattr(self, "transformer", None) is not None and hasattr(
            self.transformer, "reset_online_rebalancer"
        ):
            self.transformer.reset_online_rebalancer()
        if getattr(self, "_runtime_state", None) is not None:
            self._runtime_state.cleanup(preserve_topology=preserve_topology)
        vae = getattr(self, "vae", None)
        if vae is not None:
            if hasattr(vae, "cleanup"):
                vae.cleanup()
            else:
                if hasattr(vae, "reset_w8_adaptive_state"):
                    vae.reset_w8_adaptive_state()
                vae._w5_out_buf = None
                vae._w5_out_buf_key = None
                decoder = getattr(vae, "decoder", None)
                if decoder is not None:
                    rope_3d = getattr(decoder, "_cached_rope_tables", None)
                    if rope_3d is not None:
                        rope_3d.clear()
                    rope_2d = getattr(decoder, "_cached_rope_tables_2d", None)
                    if rope_2d is not None:
                        rope_2d.clear()
        text_encoder = getattr(self, "text_encoder", None)
        if text_encoder is not None and hasattr(text_encoder, "cleanup"):
            text_encoder.cleanup()

    def _release_attention_runtimes(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u2_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            super()._release_attention_runtimes()
            self._clear_u2_runtime_caches(preserve_topology=True)

    def sleep(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u2_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            super().sleep()

    def wake_up(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u2_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            super().wake_up()

    def cleanup(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u2_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            if (
                self.device.type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_initialized()
            ):
                torch.cuda.synchronize(self.device)
            self._clear_u2_runtime_caches()
            super().cleanup()
