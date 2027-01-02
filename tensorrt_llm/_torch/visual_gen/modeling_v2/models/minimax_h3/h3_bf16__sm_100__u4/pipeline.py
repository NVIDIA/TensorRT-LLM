# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Flattened Modeling V2 target pipeline for MiniMax-H3 BF16 on 4x SM100 (Ulysses=4, graph-off)."""

from __future__ import annotations

import contextvars
import gc
import time
import traceback
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from diffusers import MiniMaxH3Scheduler
from PIL import Image
from torch.distributed.constants import default_pg_timeout
from transformers import AutoConfig

from tensorrt_llm._torch.visual_gen.checkpoints import WeightLoader
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from ..components.text_encoder import encode_text_tokens
from ..kernels.interstep_scheduler_triton import (
    H3InterstepSchedule,
    build_interstep_schedule,
    fused_interstep_scheduler_step,
    schedule_matches_scheduler,
)
from ..ops.sdpa import cleanup_flashinfer_cute_sdpa_caches
from ..ops.text_attention import text_causal_attention_available
from ..ops.vsa import build_h3_vsa_metadata
from ..packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_FPS,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    MINIMAX_H3_TEXT_TAG,
    audio_latent_num_frames,
    build_row_timestep_plan_on_device,
    patchify_video_latents,
    video_latent_num_frames,
)
from ..packing import build_packed_sequence_cached as build_packed_sequence
from ..pipeline import H3PipelineBase, _check_denoise_step, _component_skipped
from ..target_utils import (
    broadcast_tensor_from_rank0,
    normalize_bf16_sm100_config,
    setup_text_encoder_tp_group,
    single_thread_cpu_ops,
)
from .components.dense_attention import PADDED_ATTENTION, warm_small_dense_sdpa
from .components.hetero_fmha import calibrate_and_apply_hetero_fmha
from .components.linear import TensorParallelSubgroup
from .components.sequence_sharder import prewarm_hetero_token_balance
from .components.tiled_vae import TiledAutoencoderKLMiniMaxH3, resolve_vae_rank0_gather_mode
from .components.transformer import (
    MiniMaxH3Transformer3DModel,
    takes_key_padding_mask,
    trunk_attention_for,
)
from .components.vae import (
    _prepare_audio_vae_decoder,
    _prepare_vae_decoder,
    cleanup_audio_vae_graphs,
    cleanup_vae_caches,
    decode_audio,
    decode_video,
    ensure_audio_vae_graph_captured,
    set_audio_vae_graph_off_compile_enabled,
)
from .ops.linear import register_h3_to_out_tunable_tactic
from .ops.ulysses_qkv import cleanup_ulysses_p2p_workspaces
from .runtime_state import U4RuntimeState, u4_runtime_state_context

if TYPE_CHECKING:
    from .text_encoder import MiniMaxH3TensorParallelTextEncoder

_GRAPH_OFF_COMPILE_OPTIONS = {
    "triton.cudagraphs": False,
    "triton.cudagraph_trees": False,
    "autotune_cudagraph_benchmarking": False,
    "max_autotune": False,
    "max_autotune_gemm": False,
    "max_autotune_pointwise": False,
    "coordinate_descent_tuning": False,
}

_SM100_U4_PROJ_MS = (8848, 8856, 8931, 8960, 9216, 9240, 9460, 9472, 9728)
_SM100_U4_AUDIO_MS = (410, 414)
_SM100_U4_DIT_LOCAL_MS = (
    7680,
    7936,
    7968,
    8192,
    8224,
    8448,
    8480,
    8704,
    8736,
    8960,
    8992,
    9216,
    9248,
    9472,
    9504,
    9728,
    9760,
    9984,
    10016,
    10240,
    10272,
    10496,
    10528,
)
_SM100_U4_TE_WARM_LENGTHS = (
    128,
    129,
    130,
    132,
    136,
    144,
    160,
    176,
    192,
    208,
    224,
    240,
    256,
)


def _graph_off_compile_options() -> dict[str, bool]:
    """Return per-call torch.compile graph-off options without mutating global Inductor config."""
    return dict(_GRAPH_OFF_COMPILE_OPTIONS)


@dataclass
class _FusedInterstepState:
    video_schedule: H3InterstepSchedule
    audio_schedule: H3InterstepSchedule
    step_flags: torch.Tensor
    pending_step_index: int | None = None
    next_step_index: int = 0
    steps_recorded: int = 0


class MiniMaxH3Bf16Sm100U4Pipeline(H3PipelineBase):
    """Deployment target for MiniMax-H3 BF16 on 4x SM100 with Ulysses=4 (CUDA Graph OFF)."""

    @staticmethod
    def _normalize_pipeline_config(
        pipeline_config: DiffusionPipelineConfig,
    ) -> DiffusionPipelineConfig:
        return normalize_bf16_sm100_config(pipeline_config, internal_backend="FLASHINFER")

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        pipeline_config = self._normalize_pipeline_config(pipeline_config)
        self.text_encoder_tp_size = int(
            getattr(getattr(pipeline_config, "parallel", None), "text_encoder_tp_size", 1)
        )
        vgm = getattr(pipeline_config, "visual_gen_mapping", None)
        world_size = vgm.world_size if vgm is not None else pipeline_config.mapping.world_size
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
                raise NotImplementedError(f"MiniMax-H3 Ulysses requires {PADDED_ATTENTION}.")
        self._text_encoder_tp_group = setup_text_encoder_tp_group(
            self.text_encoder_tp_size, world_size, pipeline_config.mapping.rank
        )
        self._text_encoder_is_fused = False
        self._text_encoder_checkpoint_dir: str | None = None
        self._text_encoder_hidden_size: int | None = None
        self.workflow = pipeline_config.extra_attrs.get("workflow", "fl2va")
        self._error_coord_gloo_group = None
        self._runtime_state = U4RuntimeState()
        self._rng_executor: Optional[ThreadPoolExecutor] = None
        self._randn_video_buf: Optional[torch.Tensor] = None
        self._randn_audio_buf: Optional[torch.Tensor] = None
        self._randn_transfer_event: Optional[torch.cuda.Event] = None
        self._h2d_staging_bufs: dict[str, torch.Tensor] = {}
        self._h2d_staging_events: dict[str, torch.cuda.Event] = {}
        self._video_timesteps_cpu: Optional[list[float]] = None
        self._audio_timesteps_cpu: Optional[list[float]] = None
        with u4_runtime_state_context(self._runtime_state):
            super().__init__(pipeline_config)
        self._setup_error_coord_group()

    @property
    def _uses_tensor_parallel_text_encoder(self) -> bool:
        return self.text_encoder_tp_size > 1

    @property
    def _loads_text_encoder_on_this_rank(self) -> bool:
        return self.rank < self.text_encoder_tp_size

    def _init_transformer(self) -> None:
        config = self.pipeline_config.primary_model_config
        self.transformer = MiniMaxH3Transformer3DModel(
            config, attention_cls=trunk_attention_for(config)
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
        with u4_runtime_state_context(self._runtime_state):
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

    def post_load_weights(self) -> None:
        with u4_runtime_state_context(self._runtime_state):
            super(H3PipelineBase, self).post_load_weights()
            self._configure_scheduler_shifts()
            if self.vae is not None and self.device.type == "cuda":
                _prepare_vae_decoder(self.vae)
            if self.audio_vae is not None:
                removed = _prepare_audio_vae_decoder(self.audio_vae)
                if removed:
                    logger.info(
                        f"MiniMax-H3 audio VAE: folded {removed} weight_norm modules into static weights"
                    )
            if self.transformer is not None and self.device.type == "cuda":
                calibrate_and_apply_hetero_fmha(self.transformer)
                prewarm_hetero_token_balance(self.transformer)

    def _setup_error_coord_group(self) -> None:
        """Create an optional CPU-only Gloo group for zero-GPU-stall Python error coordination."""
        self._error_coord_gloo_group = None
        if self.world_size <= 1 or not dist.is_initialized():
            return
        if not hasattr(dist, "is_gloo_available") or not dist.is_gloo_available():
            return

        agree_dev = self.device if self.device.type == "cuda" else torch.device("cpu")
        gloo_pg = None
        local_ok = 0
        try:
            gloo_pg = dist.new_group(backend="gloo", timeout=default_pg_timeout)
            local_ok = 1 if gloo_pg is not None else 0
        except (RuntimeError, OSError, ValueError) as exc:
            logger.info(
                "MiniMax-H3 CPU Gloo error-coordination group unavailable (%s); "
                "using NCCL error coordination.",
                exc,
            )
            gloo_pg = None
            local_ok = 0

        flag = torch.tensor([local_ok], dtype=torch.int32, device=agree_dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if int(flag.item()) != 1 or gloo_pg is None:
            return

        probe_ok = 0
        try:
            probe = torch.zeros(1, dtype=torch.int32)
            dist.all_reduce(probe, op=dist.ReduceOp.MAX, group=gloo_pg)
            probe_ok = 1
        except (RuntimeError, OSError, ValueError) as exc:
            logger.info(
                "MiniMax-H3 CPU Gloo error-coordination probe failed (%s); "
                "using NCCL error coordination.",
                exc,
            )
            probe_ok = 0

        flag.fill_(probe_ok)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if int(flag.item()) == 1:
            self._error_coord_gloo_group = gloo_pg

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
        if not force_pinned_stage:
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

    @staticmethod
    def _clear_vae_decoder_rope_caches(vae: Any) -> None:
        decoder = getattr(vae, "decoder", None) if vae is not None else None
        if decoder is None:
            return
        for attr in ("_cached_rope_tables", "_cached_rope_tables_2d"):
            cache = getattr(decoder, attr, None)
            if isinstance(cache, dict):
                cache.clear()

    def _release_attention_runtimes(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u4_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            super()._release_attention_runtimes()
            if rt_state is not None:
                rt_state.cleanup(preserve_topology=True)
            if self.vae is not None:
                if hasattr(self.vae, "cleanup"):
                    self.vae.cleanup(clear_compiled=False)
                self._clear_vae_decoder_rope_caches(self.vae)
            if self.audio_vae is not None:
                cleanup_audio_vae_graphs(self.audio_vae)
            if getattr(self, "text_encoder", None) is not None and hasattr(
                self.text_encoder, "cleanup"
            ):
                self.text_encoder.cleanup(clear_compiled=False)
            self._release_h2d_staging_buffers()
            self._release_randn_buffers()
            self._audio_decode_stream = None

    def sleep(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u4_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            super().sleep()

    def wake_up(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u4_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            super().wake_up()

    def cleanup(self) -> None:
        rt_state = getattr(self, "_runtime_state", None)
        with u4_runtime_state_context(rt_state) if rt_state is not None else nullcontext():
            if (
                self.device.type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_initialized()
            ):
                torch.cuda.synchronize(self.device)
            executor = getattr(self, "_rng_executor", None)
            if executor is not None:
                executor.shutdown(wait=True)
                self._rng_executor = None
            if rt_state is not None:
                rt_state.cleanup(preserve_topology=False)
            if self.vae is not None:
                if hasattr(self.vae, "cleanup"):
                    self.vae.cleanup(clear_compiled=True)
                self._clear_vae_decoder_rope_caches(self.vae)
                cleanup_vae_caches(self.vae)
            if self.audio_vae is not None:
                cleanup_audio_vae_graphs(self.audio_vae)
                cleanup_vae_caches(self.audio_vae)
            if getattr(self, "text_encoder", None) is not None and hasattr(
                self.text_encoder, "cleanup"
            ):
                self.text_encoder.cleanup(clear_compiled=True)
            self._release_h2d_staging_buffers()
            self._release_randn_buffers()
            cleanup_ulysses_p2p_workspaces()
            cleanup_flashinfer_cute_sdpa_caches()
            self._audio_decode_stream = None
            super().cleanup()

    def _load_tensor_parallel_text_encoder(
        self,
        checkpoint_dir: str,
        device: torch.device,
    ) -> "MiniMaxH3TensorParallelTextEncoder":
        from .text_encoder import MiniMaxH3TensorParallelTextEncoder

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
        text_encoder = text_encoder.eval()
        text_encoder.set_compiled_tp1_enabled(True)
        return text_encoder

    def _load_text_encoder(self, checkpoint_dir: str, device: torch.device, offloaded):
        self._text_encoder_checkpoint_dir = checkpoint_dir
        self._text_encoder_is_fused = False
        try:
            te_cfg = AutoConfig.from_pretrained(checkpoint_dir, subfolder="text_encoder")
            if hasattr(te_cfg, "text_config") and hasattr(te_cfg.text_config, "hidden_size"):
                self._text_encoder_hidden_size = int(te_cfg.text_config.hidden_size)
        except (OSError, ValueError) as exc:
            logger.warning("Could not read text_encoder hidden_size from config: %s", exc)
            self._text_encoder_hidden_size = None
        if not self._loads_text_encoder_on_this_rank:
            logger.info("MiniMax-H3 rank %d receives prompt embeddings from rank 0", self.rank)
            return None
        if self._uses_tensor_parallel_text_encoder:
            self._text_encoder_is_fused = True
            return self._load_tensor_parallel_text_encoder(checkpoint_dir, device)
        if (
            device.type == "cuda"
            and self.workflow != "ref2va"
            and "text_encoder" not in offloaded
            and text_causal_attention_available()
        ):
            logger.info("MiniMax-H3 loading fused 50-layer text-only encoder at tp_size=1")
            self._text_encoder_is_fused = True
            return self._load_tensor_parallel_text_encoder(checkpoint_dir, device)
        return super()._load_text_encoder(checkpoint_dir, device, offloaded)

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

        if self.text_encoder_tp_size == 1 and not keyframes:
            local_hidden = (
                int(self._text_encoder_hidden_size)
                if self._text_encoder_hidden_size is not None
                and int(self._text_encoder_hidden_size) > 0
                else 0
            )
            prompt_ids: list[int] | None = None
            local_seq_len = 0
            if self.tokenizer is not None and local_hidden > 0:
                try:
                    prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
                    local_seq_len = len(prompt_ids)
                except (ValueError, RuntimeError):
                    prompt_ids = None
                    local_seq_len = 0
            use_fast = False
            agreed_hidden = 0
            agreed_seq = 0
            if dist.is_initialized():
                gloo_pg = getattr(self, "_error_coord_gloo_group", None)
                if gloo_pg is not None:
                    agree = torch.tensor(
                        [local_hidden, -local_hidden, local_seq_len, -local_seq_len],
                        dtype=torch.int64,
                    )
                    dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=gloo_pg)
                else:
                    agree_dev = (
                        self.device
                        if dist.get_backend() == "nccl" and self.device.type == "cuda"
                        else torch.device("cpu")
                    )
                    agree = torch.tensor(
                        [local_hidden, -local_hidden, local_seq_len, -local_seq_len],
                        dtype=torch.int64,
                        device=agree_dev,
                    )
                    dist.all_reduce(agree, op=dist.ReduceOp.MIN)
                min_hidden, max_hidden = int(agree[0].item()), -int(agree[1].item())
                min_seq, max_seq = int(agree[2].item()), -int(agree[3].item())
                if (
                    min_hidden > 0
                    and min_hidden == max_hidden
                    and min_seq > 0
                    and min_seq == max_seq
                ):
                    use_fast = True
                    agreed_hidden = min_hidden
                    agreed_seq = min_seq
            elif local_hidden > 0 and local_seq_len > 0:
                use_fast = True
                agreed_hidden = local_hidden
                agreed_seq = local_seq_len

            if use_fast:
                text_token_tags = torch.full((agreed_seq,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
                prompt_embeds: torch.Tensor | None = None
                with self._coordinate_text_encoder_errors():
                    if self._loads_text_encoder_on_this_rank:
                        assert prompt_ids is not None
                        prompt_embeds = self._encode_text_tokens(prompt_ids, {})
                        if tuple(prompt_embeds.shape) != (1, agreed_seq, agreed_hidden):
                            raise RuntimeError(
                                f"MiniMax-H3 text encoder returned shape {tuple(prompt_embeds.shape)}, "
                                f"expected (1, {agreed_seq}, {agreed_hidden})."
                            )
                if self.rank == 0:
                    assert prompt_embeds is not None
                    prompt_embeds = prompt_embeds.to(
                        device=self.device, dtype=self.dtype
                    ).contiguous()
                else:
                    prompt_embeds = torch.empty(
                        (1, agreed_seq, agreed_hidden),
                        dtype=self.dtype,
                        device=self.device,
                    )
                if dist.is_initialized():
                    dist.broadcast(prompt_embeds, src=0)
                return prompt_embeds, text_token_tags

        prompt_embeds = None
        text_token_tags = None
        with self._coordinate_text_encoder_errors():
            if self._loads_text_encoder_on_this_rank:
                prompt_embeds, text_token_tags = self._encode_prompt_local(prompt, keyframes)

        if self.text_encoder_tp_size == self.world_size:
            assert prompt_embeds is not None and text_token_tags is not None
            prompt_embeds = prompt_embeds.to(device=self.device, dtype=self.dtype).contiguous()
            if dist.is_initialized():
                dist.broadcast(prompt_embeds, src=0)
            return prompt_embeds, text_token_tags.cpu()

        prompt_embeds = self._broadcast_tensor_from_rank0(prompt_embeds, dtype=self.dtype)
        text_token_tags = self._broadcast_tensor_from_rank0(text_token_tags, dtype=torch.long)
        return prompt_embeds, text_token_tags.cpu()

    @contextmanager
    def _coordinate_text_encoder_errors(self) -> Iterator[None]:
        if self.world_size == 1 or not dist.is_initialized():
            yield
            return

        gloo_pg = getattr(self, "_error_coord_gloo_group", None)
        if gloo_pg is not None:
            failed_rank = torch.zeros(1, dtype=torch.int32)
        else:
            failed_rank = torch.zeros(1, dtype=torch.int32, device=self.device)
        local_error: Exception | None = None
        try:
            yield
        except Exception as error:
            local_error = error
            failed_rank.fill_(self.rank + 1)

        if gloo_pg is not None:
            dist.all_reduce(failed_rank, op=dist.ReduceOp.MAX, group=gloo_pg)
        else:
            dist.all_reduce(failed_rank, op=dist.ReduceOp.MAX)
        failed_rank_id = int(failed_rank.item()) - 1
        if failed_rank_id >= 0:
            message = f"MiniMax-H3 text encoding failed on rank {failed_rank_id}"
            if local_error is not None:
                message += f": {local_error}"
            raise RuntimeError(message) from local_error

    @contextmanager
    def _coordinate_startup_errors(self, phase: str) -> Iterator[None]:
        """Synchronize one-time startup/warmup work on the default process group while propagating rank errors."""
        if self.world_size == 1 or not dist.is_initialized():
            yield
            return

        coord_dev = (
            self.device
            if dist.get_backend() == "nccl" and self.device.type == "cuda"
            else torch.device("cpu")
        )
        failed_rank = torch.zeros(1, dtype=torch.int32, device=coord_dev)
        local_error: Exception | None = None
        try:
            yield
        except Exception as error:
            local_error = error
            failed_rank.fill_(self.rank + 1)

        dist.all_reduce(failed_rank, op=dist.ReduceOp.MAX)
        failed_rank_id = int(failed_rank.item()) - 1
        if failed_rank_id >= 0:
            message = f"MiniMax-H3 startup phase '{phase}' failed on rank {failed_rank_id}"
            if local_error is not None:
                message += f": {local_error}"
            raise RuntimeError(message) from local_error

    def _encode_text_tokens(
        self, token_ids: list[int], vision_inputs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if self._uses_tensor_parallel_text_encoder:
            if vision_inputs:
                raise NotImplementedError(
                    "MiniMax-H3 tensor-parallel text encoder currently supports "
                    "text-only prompts; set text_encoder_tp_size=1 for requests "
                    "with Qwen3-VL vision inputs."
                )
            input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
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

    def _coalesce_pre_h2d_enabled(self) -> bool:
        return self.device.type == "cuda" and torch.cuda.is_available()

    def _pre_pinned_coalesced_h2d_enabled(self) -> bool:
        return self.device.type == "cuda" and torch.cuda.is_available()

    def _set_timesteps_cpu(self, num_inference_steps: int) -> None:
        self.scheduler.set_timesteps(num_inference_steps, device="cpu")
        self.audio_scheduler.set_timesteps(num_inference_steps, device="cpu")
        video_ts_cpu_t = self.scheduler.timesteps
        audio_ts_cpu_t = self.audio_scheduler.timesteps
        video_sigmas_cpu_t = (
            self.scheduler.sigmas
            if hasattr(self.scheduler, "sigmas") and isinstance(self.scheduler.sigmas, torch.Tensor)
            else None
        )
        audio_sigmas_cpu_t = (
            self.audio_scheduler.sigmas
            if hasattr(self.audio_scheduler, "sigmas")
            and isinstance(self.audio_scheduler.sigmas, torch.Tensor)
            else None
        )
        self._video_timesteps_cpu = video_ts_cpu_t.tolist()
        self._audio_timesteps_cpu = audio_ts_cpu_t.tolist()
        self._video_interstep_schedule = build_interstep_schedule(
            self.scheduler,
            timesteps_cpu=video_ts_cpu_t,
            sigmas_cpu=video_sigmas_cpu_t,
        )
        self._audio_interstep_schedule = build_interstep_schedule(
            self.audio_scheduler,
            timesteps_cpu=audio_ts_cpu_t,
            sigmas_cpu=audio_sigmas_cpu_t,
        )

    def _scheduler_step(
        self,
        latents,
        extra_stream_latents,
        noise_pred,
        extra_noise_preds,
        timestep,
        scheduler,
        extra_stream_schedulers,
        scheduler_step_kwargs=None,
        extra_stream_timesteps=None,
    ):
        """Fuse video/audio FP32 scheduler update and validity checks into one Triton launch."""
        state = getattr(self, "_active_interstep_state", None)
        if state is not None and state.pending_step_index is not None:
            step_idx = state.pending_step_index
            audio_sched = extra_stream_schedulers.get("audio") if extra_stream_schedulers else None
            audio_lat = extra_stream_latents.get("audio") if extra_stream_latents else None
            audio_noise = extra_noise_preds.get("audio") if extra_noise_preds else None
            can_fuse = (
                not scheduler_step_kwargs
                and scheduler is self.scheduler
                and audio_sched is self.audio_scheduler
                and len(extra_stream_schedulers or {}) == 1
                and len(extra_noise_preds or {}) == 1
                and step_idx == state.next_step_index
                and 0 <= step_idx < state.video_schedule.num_steps
                and latents.device.type == "cuda"
                and latents.dtype == torch.float32
                and noise_pred.dtype == torch.float32
                and audio_lat is not None
                and audio_noise is not None
                and audio_lat.device == latents.device
                and audio_lat.dtype == torch.float32
                and audio_noise.dtype == torch.float32
            )
            if can_fuse:
                t_start = time.time()
                next_video, next_audio = fused_interstep_scheduler_step(
                    latents,
                    noise_pred,
                    state.video_schedule,
                    step_idx,
                    audio_sample=audio_lat,
                    audio_velocity=audio_noise,
                    audio_schedule=state.audio_schedule,
                    step_flags=state.step_flags,
                    inplace=True,
                )
                extra_stream_latents["audio"] = next_audio
                scheduler._step_index = step_idx + 1
                audio_sched._step_index = step_idx + 1
                state.pending_step_index = None
                state.next_step_index = step_idx + 1
                state.steps_recorded = max(state.steps_recorded, step_idx + 1)
                return next_video, extra_stream_latents, time.time() - t_start
            state.pending_step_index = None
            state.next_step_index = step_idx + 1
            state.steps_recorded = max(state.steps_recorded, step_idx + 1)
            if 0 <= step_idx < state.step_flags.shape[0]:
                if noise_pred.numel() > 0:
                    state.step_flags[step_idx, 0] = (~torch.isfinite(noise_pred).all()).to(
                        torch.int32
                    )
                    state.step_flags[step_idx, 2] = noise_pred.any().to(torch.int32)
                if audio_noise is not None and audio_noise.numel() > 0:
                    state.step_flags[step_idx, 1] = (~torch.isfinite(audio_noise).all()).to(
                        torch.int32
                    )
                    state.step_flags[step_idx, 3] = audio_noise.any().to(torch.int32)
        return super()._scheduler_step(
            latents,
            extra_stream_latents,
            noise_pred,
            extra_noise_preds,
            timestep,
            scheduler,
            extra_stream_schedulers,
            scheduler_step_kwargs=scheduler_step_kwargs,
            extra_stream_timesteps=extra_stream_timesteps,
        )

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
        return True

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
        ctx = contextvars.copy_context()
        return self._get_rng_executor().submit(
            ctx.run, self._fill_cpu_latents, video_buf, audio_buf, generator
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
        return True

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
    ) -> torch.Tensor | None:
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

    def _get_audio_decode_stream(self, device: torch.device | None = None) -> torch.cuda.Stream:
        target_dev = self.device if device is None else device
        stream = getattr(self, "_audio_decode_stream", None)
        if stream is None or not self._same_cuda_device(stream.device, target_dev):
            stream = torch.cuda.Stream(device=target_dev, priority=-1)
            self._audio_decode_stream = stream
        return stream

    @staticmethod
    def _use_audio_concurrent_vae_route(
        *,
        audio_owner_group_rank: int,
        rank0_only_out: bool,
    ) -> bool:
        return (
            audio_owner_group_rank == 0
            and rank0_only_out
            and resolve_vae_rank0_gather_mode() == "p2p"
        )

    def decode_latents(
        self,
        latents: torch.Tensor,
        decode_fn,
        extra_latents=None,
    ):
        """Overlap Audio VAE decoding cleanly behind Video VAE decoding."""
        with u4_runtime_state_context(self._runtime_state):
            return self._decode_latents_impl(latents, decode_fn, extra_latents=extra_latents)

    def _decode_latents_impl(
        self,
        latents: torch.Tensor,
        decode_fn,
        extra_latents=None,
    ):
        vgm = self.pipeline_config.visual_gen_mapping if self._parallel_vae_enabled else None
        if self._parallel_vae_enabled:
            assert vgm is not None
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
            assert vgm is not None and vgm.vae_group is not None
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
                ensure_audio_vae_graph_captured(
                    self.audio_vae,
                    self.device,
                    audio_latents,
                    num_audio_latents,
                    stream=audio_stream,
                )
                wave_done_event = torch.cuda.Event()

            rank0_global = dist.get_global_rank(vae_group, 0)
            rank0_only_out = rank0_global == 0 and hasattr(self.vae, "rank0_only_output_context")
            rank0_ctx = (
                self.vae.rank0_only_output_context(True) if rank0_only_out else nullcontext()
            )
            if self._use_audio_concurrent_vae_route(
                audio_owner_group_rank=audio_owner_group_rank,
                rank0_only_out=rank0_only_out,
            ):
                audio_result_early: torch.Tensor | None = None
                audio_done: torch.cuda.Event | None = None
                audio_launched = False
                denoise_done: torch.cuda.Event | None = None
                if group_rank == 0:
                    assert audio_stream is not None
                    denoise_done = torch.cuda.Event(enable_timing=True)
                    denoise_done.record(primary_stream)

                audio_exc_early: list[BaseException] = []

                def _launch_audio_concurrent() -> None:
                    nonlocal audio_launched, audio_result_early, audio_done
                    if audio_launched:
                        return
                    audio_launched = True
                    assert audio_stream is not None and denoise_done is not None
                    try:
                        audio_stream.wait_event(denoise_done)
                        audio_latents.record_stream(audio_stream)
                        with (
                            torch.cuda.stream(audio_stream),
                            torch.autocast(device_type="cuda", enabled=False),
                        ):
                            audio_raw = audio_fn(audio_latents)
                            audio_result_early = audio_raw.contiguous().clone()
                        audio_done = torch.cuda.Event(enable_timing=True)
                        audio_done.record(audio_stream)
                        if (
                            isinstance(audio_result_early, torch.Tensor)
                            and audio_result_early.is_cuda
                        ):
                            audio_result_early.record_stream(primary_stream)
                    except Exception as exc:
                        if exc.__traceback__ is not None:
                            traceback.clear_frames(exc.__traceback__)
                        audio_exc_early.append(exc)
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()

                overlap_ctx_early = (
                    self.vae.audio_overlap_context(
                        audio_owner_group_rank,
                        None,
                        audio_first=False,
                        audio_concurrent=True,
                        pre_audio_events=None,
                        audio_launch_cb=_launch_audio_concurrent if group_rank == 0 else None,
                    )
                    if hasattr(self.vae, "audio_overlap_context")
                    else nullcontext(None)
                )
                try:
                    with rank0_ctx, overlap_ctx_early:
                        video_result = decode_fn(latents)
                    if group_rank == 0 and not audio_launched:
                        _launch_audio_concurrent()
                finally:
                    if group_rank == 0 and audio_done is not None:
                        primary_stream.wait_event(audio_done)
                if audio_exc_early:
                    raise audio_exc_early[0]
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

        with (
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
        output_type: Literal["pt", "latent"] = "pt",
    ) -> PipelineOutput:
        manager = getattr(self, "_sleep_manager", None)
        with (
            u4_runtime_state_context(self._runtime_state),
            manager.generation() if manager is not None else nullcontext(),
        ):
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
                self.device.type == "cuda"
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
            uses_base_timesteps = (
                type(self)._set_timesteps is MiniMaxH3Bf16Sm100U4Pipeline._set_timesteps
            )
            timesteps_prepared_cpu = False
            prompt_embeds: Optional[torch.Tensor] = None
            text_token_tags: Optional[torch.Tensor] = None
            if conditioning is None:
                prompt_embeds, text_token_tags = self._encode_prompt(prompt, keyframes)
            with single_thread_cpu_ops(self.world_size > 1):
                if conditioning is None:
                    audio_condition_latents = None
                    assert prompt_embeds is not None and text_token_tags is not None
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
                            early_refined_text_embeds = (
                                self.transformer.prepare_refined_text_embeds(prompt_embeds)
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
                row_timestep_plan, ts_idx_bounds = build_row_timestep_plan_on_device(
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
                prepare_sharded_step_plan = getattr(
                    self.transformer, "prepare_sharded_step_plan", None
                )
                can_use_sharded_interstep = (
                    prepare_sharded_step_plan is not None
                    and getattr(getattr(self.transformer, "sharder", None), "size", 1) > 1
                    and isinstance(self.scheduler, MiniMaxH3Scheduler)
                    and isinstance(self.audio_scheduler, MiniMaxH3Scheduler)
                    and not getattr(self, "_transformer_quant_dispatchers", None)
                    and not getattr(self, "_cuda_graph_runners", None)
                    and not (
                        getattr(self, "cache_accelerator", None)
                        and self.cache_accelerator.is_enabled()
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
                        unique_ts_list = [
                            unique_timesteps for unique_timesteps, _ in row_timestep_plan
                        ]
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
                            condition_video_latents=condition_prefix
                            if condition_rows > 0
                            else None,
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
        fused_interstep_state: Optional[_FusedInterstepState] = None
        if (
            self.device.type == "cuda"
            and latents.dtype == torch.float32
            and audio_latents.dtype == torch.float32
            and getattr(self.scheduler, "_step_index", None) is None
            and getattr(self.audio_scheduler, "_step_index", None) is None
            and (getattr(self.scheduler, "_begin_index", None) or 0) == 0
            and (getattr(self.audio_scheduler, "_begin_index", None) or 0) == 0
            and not (
                getattr(self, "cache_accelerator", None) and self.cache_accelerator.is_enabled()
            )
        ):
            v_sched = getattr(self, "_video_interstep_schedule", None)
            if not schedule_matches_scheduler(v_sched, self.scheduler):
                v_sched = build_interstep_schedule(self.scheduler)
            a_sched = getattr(self, "_audio_interstep_schedule", None)
            if not schedule_matches_scheduler(a_sched, self.audio_scheduler):
                a_sched = build_interstep_schedule(self.audio_scheduler)
            if (
                v_sched is not None
                and a_sched is not None
                and v_sched.num_steps == a_sched.num_steps
                and v_sched.num_steps > 0
            ):
                fused_interstep_state = _FusedInterstepState(
                    video_schedule=v_sched,
                    audio_schedule=a_sched,
                    step_flags=torch.zeros(
                        (v_sched.num_steps, 4), dtype=torch.int32, device=self.device
                    ),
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
                if fused_interstep_state is not None:
                    fused_interstep_state.pending_step_index = index
                    return (
                        video_gen if video_gen.dtype == torch.float32 else video_gen.float(),
                        {
                            "audio": audio_gen
                            if audio_gen.dtype == torch.float32
                            else audio_gen.float()
                        },
                    )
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
        self._active_interstep_state = fused_interstep_state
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
                use_fused_flags = (
                    fused_interstep_state is not None and fused_interstep_state.steps_recorded > 0
                )
                if use_fused_flags:
                    assert fused_interstep_state is not None
                    reduced_flags = fused_interstep_state.step_flags[
                        : fused_interstep_state.steps_recorded
                    ]
                    dist.all_reduce(
                        reduced_flags, op=dist.ReduceOp.SUM, group=sharded_plan.sharder.group
                    )
                elif step_check_tensors:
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
                    step_idx_iter = (
                        range(fused_interstep_state.steps_recorded)
                        if use_fused_flags and fused_interstep_state is not None
                        else [s_idx for s_idx, _ in step_check_tensors]
                    )
                    for step_idx, (v_nf, a_nf, v_nz, a_nz) in zip(
                        step_idx_iter, check_results, strict=True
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
            self._active_interstep_state = None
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
        if output_type == "latent":
            timer.mark_post_start()
            timer.mark_end()
            return timer.fill(
                PipelineOutput(
                    video=generated_latents,
                    audio=extra_latents["audio"],
                )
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
                "audio": (
                    audio_latents,
                    lambda rows: self._decode_audio(rows, num_audio_latents),
                )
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

    def torch_compile(self) -> None:
        with u4_runtime_state_context(self._runtime_state):
            self._torch_compile_impl()

    def _torch_compile_impl(self) -> None:
        compile_options = _graph_off_compile_options()
        if self.transformer is not None and self.device.type == "cuda":
            calibrate_and_apply_hetero_fmha(self.transformer)
            prewarm_hetero_token_balance(self.transformer)

        self._remove_nccl_window_tensor_scope_hooks()
        tc_config = self.pipeline_config.torch_compile
        compile_mode = "default"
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
                        f"({len(blocks)} blocks, mode={compile_mode})"
                    )
                    compiled_blocks = [
                        torch.compile(
                            block,
                            options=compile_options,
                            dynamic=True,
                            fullgraph=tc_config.enable_fullgraph,
                        )
                        for block in blocks
                    ]
                    setattr(model, block_name, nn.ModuleList(compiled_blocks))
            else:
                logger.info(f"torch.compile: {name} (whole module, mode={compile_mode})")
                compiled = torch.compile(
                    model,
                    options=compile_options,
                    dynamic=True,
                    fullgraph=tc_config.enable_fullgraph,
                )
                self.set_submodule(name, compiled)
        self._publish_denoise_step(None)
        self._install_nccl_window_tensor_scope_hooks()

        if self.vae is not None:
            blocks = self.vae.decoder.transformer_blocks
            logger.info(
                f"torch.compile: vae.decoder.transformer_blocks ({len(blocks)} blocks, mode=default)"
            )
            self.vae.decoder.transformer_blocks = torch.nn.ModuleList(
                torch.compile(
                    block,
                    options=compile_options,
                    dynamic=True,
                    fullgraph=tc_config.enable_fullgraph,
                )
                for block in blocks
            )

        if self.audio_vae is not None:
            set_audio_vae_graph_off_compile_enabled(self.audio_vae, bool(tc_config.enable))

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        with u4_runtime_state_context(self._runtime_state):
            self._run_warmup_impl(height, width, num_frames, steps)

    def _run_warmup_impl(self, height: int, width: int, num_frames: int, steps: int) -> None:
        if self.workflow != "ref2va":
            with self._coordinate_startup_errors("text_encoder_compile_warmup"):
                if (
                    self._loads_text_encoder_on_this_rank
                    and getattr(self, "_text_encoder_is_fused", False)
                    and self.text_encoder is not None
                    and hasattr(self.text_encoder, "warm_compiled_tp1")
                ):
                    with self.offloader.context_if_requested("text_encoder"):
                        self.text_encoder.warm_compiled_tp1(warm_lengths=_SM100_U4_TE_WARM_LENGTHS)
            super()._run_warmup(height, width, num_frames, steps)
            if self.device.type == "cuda":
                num_heads = 14
                head_dim = 128
                if self.transformer is not None:
                    cfg = getattr(self.transformer, "config", None)
                    refiner = getattr(self.transformer, "token_refiner", None)
                    sharder = getattr(refiner, "sharder", None) or getattr(
                        self.transformer, "sharder", None
                    )
                    if cfg is not None:
                        shard_sz = max(1, int(getattr(sharder, "size", 1)))
                        num_heads = max(1, int(getattr(cfg, "num_attention_heads", 56)) // shard_sz)
                        head_dim = int(getattr(cfg, "attention_head_dim", 128))
                warm_small_dense_sdpa(
                    self.device, self.dtype, num_heads=num_heads, head_dim=head_dim
                )
                if self.transformer is not None and hasattr(
                    self.transformer, "warm_pre_denoise_gemms"
                ):
                    with self.offloader.context_if_requested("transformer"):
                        self.transformer.warm_pre_denoise_gemms(
                            proj_ms=_SM100_U4_PROJ_MS,
                            audio_ms=_SM100_U4_AUDIO_MS,
                            dit_local_ms=_SM100_U4_DIT_LOCAL_MS,
                        )
