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

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from PIL import Image

from tensorrt_llm._torch.visual_gen.checkpoints import WeightLoader
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema, RefSlotSpec, RoleSpec
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._utils import mpi_disabled, prefer_pinned
from tensorrt_llm.logger import logger

from ...h3_pipeline.ref2va import load_references, prepare_references, validate_reference_order
from ..base_pipeline import H3PipelineBase
from ..components.dense_attention import PADDED_ATTENTION, pre_refiner_opt_enabled
from ..components.linear import TensorParallelSubgroup
from ..components.transformer import (
    MiniMaxH3Transformer3DModel,
    takes_key_padding_mask,
    trunk_attention_for,
)
from ..kernels.r5_bookend_ops import (
    PinnedLayoutStager,
    prewarm_r5_pre_pools,
    r5_pre_opt_enabled,
    r5_pre_pinned_layout_enabled,
    r5_pre_pool_prewarm_enabled,
    r5_pre_scratch_reserve_sizes,
    r5_pre_trace_enabled,
)
from ..ops.target_policy import DEFAULT_TARGET_POLICY, target_policy_context
from ..packing import MINIMAX_H3_TEXT_TAG, resolve_canvas_size

if TYPE_CHECKING:
    from .text_encoder_tp import MiniMaxH3TensorParallelTextEncoder


def _env_disabled(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _pre_te_warmup_enabled() -> bool:
    return pre_refiner_opt_enabled() and not _env_disabled("H3_DISABLE_PRE_TE_WARMUP")


def _pre_te_broadcast_opt_enabled() -> bool:
    return pre_refiner_opt_enabled() and not _env_disabled("H3_DISABLE_PRE_TE_BROADCAST_OPT")


def _pre_scratch_reserve_enabled() -> bool:
    """Return True when untimed startup warmup should pre-populate CUDACachingAllocator pools.

    Eliminates first-long-prompt ``cudaMalloc`` stalls observed on ``p0`` (e.g., 3.03 ms + 6.98 ms
    = 10.01 ms inside TokenRefiner Block 0/1 QK-Norm when prompt token count exceeds warmup).
    Opt out via ``H3_R4_PRE_SCRATCH_RESERVE=0``.
    """
    return pre_refiner_opt_enabled() and _env_bool("H3_R4_PRE_SCRATCH_RESERVE", True)


def _pre_scratch_reserve_sizes() -> tuple[int, ...]:
    """Return simultaneous byte allocations covering both small (<=1 MiB) and large (>1 MiB) pools.

    Held simultaneously in one list and immediately released so PyTorch's ``CUDACachingAllocator``
    retains warm free segments in both its small pool (2 MiB segments) and large pool (20 MiB
    segments) with zero persistent VRAM footprint during inference.
    """
    if r5_pre_pool_prewarm_enabled():
        return r5_pre_scratch_reserve_sizes()
    kib = 1024
    mib = 1024 * 1024
    return (
        # Small-pool allocations (<= 1 MiB): covers TokenRefiner QK-Norm/RoPE/tag temporaries.
        256 * kib,
        256 * kib,
        256 * kib,
        256 * kib,
        512 * kib,
        512 * kib,
        512 * kib,
        512 * kib,
        1 * mib,
        1 * mib,
        1 * mib,
        1 * mib,
        # Large-pool allocations (> 1 MiB): covers TokenRefiner QKV/FFN + packed DiT scratch up to 512 text tokens.
        2 * mib,
        4 * mib,
        8 * mib,
        16 * mib,
        32 * mib,
        64 * mib,
    )


def _reserve_pre_denoise_scratch_pool(device: torch.device) -> int:
    """Pre-warm PyTorch's CUDACachingAllocator small & large pools during untimed startup warmup.

    Returns total bytes touched (0 on CPU or when disabled). All temporary tensors are released
    before returning so steady-state VRAM usage is strictly unchanged.
    """
    if device.type != "cuda" or not torch.cuda.is_available() or not _pre_scratch_reserve_enabled():
        return 0
    if r5_pre_pool_prewarm_enabled():
        stats = prewarm_r5_pre_pools(device)
        return int(stats.get("cuda_bytes", 0))
    sizes = _pre_scratch_reserve_sizes()
    holders: list[torch.Tensor] = []
    total_bytes = 0
    try:
        with torch.cuda.device(device):
            for nbytes in sizes:
                holders.append(torch.empty((nbytes,), dtype=torch.uint8, device=device))
                total_bytes += nbytes
            del holders
            torch.cuda.synchronize(device)
    except Exception as exc:  # noqa: BLE001
        logger.warning("MiniMax-H3 warmup scratch pool pre-reservation skipped: %s", exc)
        return 0
    return total_bytes


class MiniMaxH3Pipeline(H3PipelineBase):
    """MiniMax H3 functional pipeline for text and reference conditioning."""

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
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
                raise NotImplementedError(
                    f"MiniMax-H3 Ulysses requires {PADDED_ATTENTION}. Other attention "
                    "configurations do not support the required packed-row padding mask."
                )
        self._setup_text_encoder_group(world_size)
        self._text_encoder_is_fused = False
        self._text_encoder_checkpoint_dir: str | None = None
        self._r5_meta_dev: torch.Tensor | None = None
        self._r5_meta_host: torch.Tensor | None = None
        self._r5_token_ids_host: torch.Tensor | None = None
        self._r5_layout_stager: PinnedLayoutStager | None = None

        self.workflow = pipeline_config.extra_attrs.get("workflow", "fl2va")
        super().__init__(pipeline_config)

    @property
    def ref_slot_specs(self) -> dict[str, RefSlotSpec]:
        if self.workflow == "ref2va":
            return {
                f"{kind}_reference": RefSlotSpec(
                    modality=kind, roles=[RoleSpec(role="reference", min=0, max=limit)]
                )
                for kind, limit in (("image", 9), ("video", 3), ("audio", 3))
            }
        return super().ref_slot_specs

    @property
    def extra_param_specs(self) -> dict[str, ExtraParamSchema]:
        if self.workflow != "ref2va":
            return {}
        return {
            "reference_order": ExtraParamSchema(
                type="list",
                default=None,
                validator=validate_reference_order,
                description="Ordered image:N/video:N/audio:N references (zero-based); "
                "defaults to images, videos, then audio, preserving each slot's order.",
            )
        }

    def _init_transformer(self) -> None:
        config = self.pipeline_config.primary_model_config
        self.transformer = MiniMaxH3Transformer3DModel(
            config, attention_cls=trunk_attention_for(config)
        )

    def load_transformer_weights(self, checkpoint_dir: str) -> dict:
        if self.workflow == "ref2va":
            return WeightLoader(components="transformer_ref").load_weights(
                checkpoint_dir, self.mapping
            )
        return super().load_transformer_weights(checkpoint_dir)

    def _setup_text_encoder_group(self, world_size):
        self._text_encoder_tp_group = None
        if (
            self._uses_tensor_parallel_text_encoder
            and self.text_encoder_tp_size < world_size
            and not mpi_disabled()
        ):
            raise RuntimeError(
                "MiniMax-H3 subset text_encoder_tp_size requires TLLM_DISABLE_MPI=1 "
                "so Qwen text encoder TP uses a torch process group instead of MPI collectives."
            )
        if self._uses_tensor_parallel_text_encoder and dist.is_initialized():
            text_encoder_tp_ranks = list(range(self.text_encoder_tp_size))
            if self.text_encoder_tp_size == world_size:
                group = dist.group.WORLD
            else:
                group = dist.new_group(
                    ranks=text_encoder_tp_ranks,
                    use_local_synchronization=False,
                )
            if self.rank in text_encoder_tp_ranks:
                self._text_encoder_tp_group = group

    def _load_tensor_parallel_text_encoder(
        self,
        checkpoint_dir: str,
        device: torch.device,
    ) -> "MiniMaxH3TensorParallelTextEncoder":
        # Its Triton Gluon kernel is imported only when a TP text encoder is built.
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
        # Safetensors prefetch synchronizes on the default process group. Disable
        # it when only a subset of ranks loads the text encoder.
        prefetch = self.text_encoder_tp_size == self.world_size
        weights = WeightLoader(components=PipelineComponent.TEXT_ENCODER).load_weights(
            checkpoint_dir, text_encoder_mapping, prefetch=prefetch
        )
        text_encoder.load_weights(weights)
        return text_encoder.eval()

    def _get_r5_meta_buffers(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return reusable (device, pinned-host) 12-int64 metadata tensors for H3_R5_PRE_OPT."""
        if self._r5_meta_dev is None or self._r5_meta_dev.device != self.device:
            self._r5_meta_dev = torch.zeros(12, dtype=torch.int64, device=self.device)
        else:
            self._r5_meta_dev.zero_()
        if self._r5_meta_host is None:
            if self.device.type == "cuda" and torch.cuda.is_available():
                try:
                    self._r5_meta_host = torch.zeros(
                        12, dtype=torch.int64, pin_memory=prefer_pinned()
                    )
                except Exception:
                    self._r5_meta_host = torch.zeros(12, dtype=torch.int64)
            else:
                self._r5_meta_host = torch.zeros(12, dtype=torch.int64)
        else:
            self._r5_meta_host.zero_()
        return self._r5_meta_dev, self._r5_meta_host

    def _stage_layout_tensors(self, layout):
        """Stage packed layout int64 index tensors onto ``self.device`` (single pinned DMA when R5 opt ON)."""
        if r5_pre_pinned_layout_enabled():
            if self._r5_layout_stager is None:
                self._r5_layout_stager = PinnedLayoutStager()
            return self._r5_layout_stager.stage_int64_tensors(
                (
                    layout.position_ids,
                    layout.token_tags,
                    layout.video_indices,
                    layout.audio_indices,
                    layout.text_indices,
                ),
                self.device,
            )
        return (
            layout.position_ids.to(self.device),
            layout.token_tags.to(self.device),
            layout.video_indices.to(self.device),
            layout.audio_indices.to(self.device),
            layout.text_indices.to(self.device),
        )

    def _stage_token_ids(self, token_ids: list[int]) -> torch.Tensor:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return torch.tensor([token_ids], dtype=torch.long, device=self.device)
        seq_len = len(token_ids)
        ring = getattr(self, "_r5_token_ids_ring", None)
        if ring is None:
            ring = [None, None]
            self._r5_token_ids_ring = ring
            self._r5_token_ids_ring_idx = 0
        slot = int(getattr(self, "_r5_token_ids_ring_idx", 0)) % len(ring)
        self._r5_token_ids_ring_idx = (slot + 1) % len(ring)
        buf = ring[slot]
        if buf is None or int(buf.shape[1]) < seq_len:
            capacity = max(512, seq_len)
            try:
                buf = torch.empty((1, capacity), dtype=torch.long, pin_memory=prefer_pinned())
            except Exception:
                return torch.tensor([token_ids], dtype=torch.long, device=self.device)
            ring[slot] = buf
            self._r5_token_ids_host = buf
        host_view = buf[:, :seq_len]
        host_view[0].copy_(torch.tensor(token_ids, dtype=torch.long))
        device_ids = torch.empty((1, seq_len), dtype=torch.long, device=self.device)
        device_ids.copy_(host_view, non_blocking=True)
        return device_ids

    def _encode_prompt_fused_broadcast(
        self,
        prompt: str,
        keyframes: list[Image.Image],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Coordinate TE errors, shapes, and text-only tags in 1 AllReduce + 1 Broadcast."""
        trace_on = r5_pre_trace_enabled()
        t_start = time.perf_counter() if trace_on else 0.0
        use_r5_pre = r5_pre_opt_enabled()
        # Reserve the 12-int64 device error-control buffer BEFORE encoding so error
        # coordination never requires allocation inside the exception handler.
        meta = torch.zeros(12, dtype=torch.int64, device=self.device)
        meta_host: torch.Tensor | None = None
        prompt_embeds: torch.Tensor | None = None
        text_token_tags: torch.Tensor | None = None
        tags_cpu: torch.Tensor | None = None
        local_error: Exception | None = None
        t_after_local = t_start
        if use_r5_pre:
            try:
                meta, meta_host = self._get_r5_meta_buffers()
            except Exception as buf_err:
                logger.warning(
                    "MiniMax-H3 rank %d pinned metadata allocation failed (%s); "
                    "falling back to pageable staging so TP4 collective order stays aligned.",
                    self.rank,
                    buf_err,
                )
                meta.zero_()
                meta_host = None
        try:
            if self._loads_text_encoder_on_this_rank:
                prompt_embeds, text_token_tags = self._encode_prompt_local(prompt, keyframes)
                if trace_on:
                    t_after_local = time.perf_counter()
            if self._loads_text_encoder_on_this_rank and self.rank == 0:
                if prompt_embeds is None or text_token_tags is None:
                    raise ValueError("rank 0 prompt outputs are required for MiniMax-H3 broadcast.")
                prompt_embeds = prompt_embeds.to(device=self.device, dtype=self.dtype).contiguous()
                pe_ndim = int(prompt_embeds.ndim)
                tags_ndim = int(text_token_tags.ndim)
                if 1 <= pe_ndim <= 4 and 1 <= tags_ndim <= 4:
                    tags_cpu = (
                        text_token_tags
                        if text_token_tags.device.type == "cpu"
                        else text_token_tags.cpu()
                    )
                    all_text_tags = (
                        not keyframes
                        and tags_ndim == 1
                        and bool((tags_cpu == MINIMAX_H3_TEXT_TAG).all().item())
                    )
                    meta_cpu = [0] * 12
                    meta_cpu[1] = pe_ndim
                    for idx, dim_size in enumerate(prompt_embeds.shape):
                        meta_cpu[2 + idx] = int(dim_size)
                    meta_cpu[6] = tags_ndim
                    for idx, dim_size in enumerate(text_token_tags.shape):
                        meta_cpu[7 + idx] = int(dim_size)
                    meta_cpu[11] = 1 if all_text_tags else 0
                    if use_r5_pre and meta_host is not None:
                        for idx, val in enumerate(meta_cpu):
                            meta_host[idx] = val
                        meta.copy_(meta_host, non_blocking=(self.device.type == "cuda"))
                    else:
                        meta.copy_(torch.tensor(meta_cpu, dtype=torch.int64))
        except Exception as error:
            local_error = error
            meta.zero_()
            meta[0] = self.rank + 1

        dist.all_reduce(meta, op=dist.ReduceOp.MAX)
        meta_list = meta.tolist()
        failed_rank_id = int(meta_list[0]) - 1
        if failed_rank_id >= 0:
            message = f"MiniMax-H3 text encoding failed on rank {failed_rank_id}"
            if local_error is not None:
                message += f": {local_error}"
            raise RuntimeError(message) from local_error

        pe_ndim = int(meta_list[1])
        if pe_ndim <= 0:
            prompt_embeds = self._broadcast_tensor_from_rank0(prompt_embeds, dtype=self.dtype)
            text_token_tags = self._broadcast_tensor_from_rank0(text_token_tags, dtype=torch.long)
            return prompt_embeds, text_token_tags.cpu()

        pe_shape = tuple(int(v) for v in meta_list[2 : 2 + pe_ndim])
        tags_ndim = int(meta_list[6])
        tags_shape = tuple(int(v) for v in meta_list[7 : 7 + tags_ndim])
        all_text_tags = bool(meta_list[11])

        if self.rank != 0:
            prompt_embeds = torch.empty(pe_shape, dtype=self.dtype, device=self.device)
        assert prompt_embeds is not None
        dist.broadcast(prompt_embeds, src=0)

        if trace_on:
            t_end = time.perf_counter()
            logger.info(
                "H3_R5_PRE_TRACE[rank=%d] encode_prompt_fused_broadcast: local=%.2fms total=%.2fms pe_shape=%s",
                self.rank,
                (t_after_local - t_start) * 1000.0,
                (t_end - t_start) * 1000.0,
                pe_shape,
            )

        if all_text_tags:
            if self.rank == 0 and tags_cpu is not None:
                return prompt_embeds, tags_cpu
            return prompt_embeds, torch.full(tags_shape, MINIMAX_H3_TEXT_TAG, dtype=torch.long)

        if self.rank == 0:
            assert text_token_tags is not None
            tags_dev = text_token_tags.to(device=self.device, dtype=torch.long).contiguous()
        else:
            tags_dev = torch.empty(tags_shape, dtype=torch.long, device=self.device)
        dist.broadcast(tags_dev, src=0)
        return prompt_embeds, (
            tags_cpu if self.rank == 0 and tags_cpu is not None else tags_dev.cpu()
        )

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

        if (
            self.text_encoder_tp_size < self.world_size
            and dist.is_initialized()
            and _pre_te_broadcast_opt_enabled()
        ):
            return self._encode_prompt_fused_broadcast(prompt, keyframes)

        prompt_embeds: torch.Tensor | None = None
        text_token_tags: torch.Tensor | None = None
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

    @property
    def _uses_tensor_parallel_text_encoder(self) -> bool:
        return self.text_encoder_tp_size > 1

    @property
    def _loads_text_encoder_on_this_rank(self) -> bool:
        return self.rank < self.text_encoder_tp_size

    @contextmanager
    def _coordinate_text_encoder_errors(self) -> Iterator[None]:
        """Propagate caught encoding failures before peers enter payload broadcasts."""
        if self.world_size == 1 or not dist.is_initialized():
            yield
            return

        failed_rank = torch.zeros(1, dtype=torch.int32, device=self.device)
        local_error: Exception | None = None
        try:
            yield
        except Exception as error:
            local_error = error
            failed_rank.fill_(self.rank + 1)

        dist.all_reduce(failed_rank, op=dist.ReduceOp.MAX)
        failed_rank_id = int(failed_rank.item()) - 1
        if failed_rank_id >= 0:
            message = f"MiniMax-H3 text encoding failed on rank {failed_rank_id}"
            if local_error is not None:
                message += f": {local_error}"
            raise RuntimeError(message) from local_error

    def _broadcast_tensor_from_rank0(
        self,
        tensor: torch.Tensor | None,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not dist.is_initialized():
            if tensor is None:
                raise ValueError("rank 0 tensor is required when distributed is not initialized.")
            return tensor.to(device=self.device, dtype=dtype)

        shape = torch.zeros(8, dtype=torch.long, device=self.device)
        if self.rank == 0:
            if tensor is None:
                raise ValueError("rank 0 tensor is required for MiniMax-H3 broadcast.")
            tensor = tensor.to(device=self.device, dtype=dtype).contiguous()
            shape[0] = tensor.ndim
            shape[1 : tensor.ndim + 1] = torch.tensor(tensor.shape, device=self.device)
        dist.broadcast(shape, src=0)
        ndim = int(shape[0].item())
        tensor_shape = tuple(int(value) for value in shape[1 : ndim + 1].tolist())
        if self.rank != 0:
            tensor = torch.empty(tensor_shape, dtype=dtype, device=self.device)
        dist.broadcast(tensor, src=0)
        return tensor

    def _encode_text_tokens(
        self, token_ids: list[int], vision_inputs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if self._uses_tensor_parallel_text_encoder:
            input_ids = self._stage_token_ids(token_ids)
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
                self.text_encoder = None
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self.text_encoder = super()._load_text_encoder(
                    checkpoint_dir,
                    self.device,
                    self.offloader.requested_components(),
                )
                self._text_encoder_is_fused = False
                return super()._encode_text_tokens(token_ids, vision_inputs)
            input_ids = self._stage_token_ids(token_ids)
            with self.offloader.context_if_requested("text_encoder"):
                return self.text_encoder.encode(input_ids).to(device=self.device, dtype=self.dtype)
        return super()._encode_text_tokens(token_ids, vision_inputs)

    def _encode_reference_text_tokens(
        self,
        token_ids: list[int],
        vision_inputs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Encode Ref2VA presentation tokens on owner ranks and broadcast."""
        if self._uses_tensor_parallel_text_encoder and vision_inputs:
            raise NotImplementedError(
                "MiniMax-H3 tensor-parallel text encoder currently supports "
                "text-only prompts; set text_encoder_tp_size=1 for Ref2VA "
                "requests with image or video references."
            )
        if self.world_size == 1:
            return self._encode_text_tokens(token_ids, vision_inputs)

        prompt_embeds: torch.Tensor | None = None
        with self._coordinate_text_encoder_errors():
            if self._loads_text_encoder_on_this_rank:
                prompt_embeds = self._encode_text_tokens(token_ids, vision_inputs)
        return self._broadcast_tensor_from_rank0(prompt_embeds, dtype=self.dtype)

    def _load_text_encoder(self, checkpoint_dir, device, offloaded):
        self._text_encoder_checkpoint_dir = checkpoint_dir
        self._text_encoder_is_fused = False
        if not self._loads_text_encoder_on_this_rank:
            logger.info("MiniMax-H3 rank %d receives prompt embeddings from rank 0", self.rank)
            return None
        if self._uses_tensor_parallel_text_encoder:
            self._text_encoder_is_fused = True
            encoder = self._load_tensor_parallel_text_encoder(checkpoint_dir, device)
            if "text_encoder" in offloaded and hasattr(encoder, "set_cuda_graph_enabled"):
                encoder.set_cuda_graph_enabled(False)
            return encoder
        if device.type == "cuda" and self.workflow != "ref2va" and "text_encoder" not in offloaded:
            logger.info(
                "MiniMax-H3 loading fused 50-layer text-only encoder at tp_size=1 "
                "(replaces 64-layer HF Qwen3-VL for text-only prompts, saving ~15 GiB VRAM)"
            )
            self._text_encoder_is_fused = True
            return self._load_tensor_parallel_text_encoder(checkpoint_dir, device)
        return super()._load_text_encoder(checkpoint_dir, device, offloaded)

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        ctx_fn = getattr(self, "_execution_context", None)
        ctx = (
            ctx_fn()
            if callable(ctx_fn)
            else target_policy_context(getattr(self, "_target_policy", DEFAULT_TARGET_POLICY))
        )
        with ctx:
            self._run_warmup_scoped(height, width, num_frames, steps)

    def _run_warmup_scoped(self, height: int, width: int, num_frames: int, steps: int) -> None:
        if self.workflow != "ref2va":
            if (
                _pre_te_warmup_enabled()
                and self._loads_text_encoder_on_this_rank
                and getattr(self, "_text_encoder_is_fused", False)
                and self.text_encoder is not None
                and self.device.type == "cuda"
                and "text_encoder" not in self.offloader.requested_components()
                and hasattr(self.text_encoder, "warmup_cuda_graphs")
            ):
                captured = self.text_encoder.warmup_cuda_graphs()
                if captured:
                    logger.info(
                        "MiniMax-H3 pre-captured text encoder CUDA graph buckets: %s",
                        captured,
                    )
            if _pre_te_warmup_enabled() and self.world_size > 1 and dist.is_initialized():
                dist.barrier()
            super()._run_warmup(height, width, num_frames, steps)
            reserved = _reserve_pre_denoise_scratch_pool(self.device)
            if reserved > 0 and self.rank == 0:
                logger.info(
                    "MiniMax-H3 pre-warmed CUDACachingAllocator pre_denoise scratch pools (%.1f MiB, r5_pre_opt=%s).",
                    reserved / (1024.0 * 1024.0),
                    r5_pre_opt_enabled(),
                )

    def _configure_scheduler_shifts(self):
        if self.scheduler is not None:
            self.scheduler.set_shift(self.VIDEO_SCHEDULER_SHIFT)
        if self.audio_scheduler is not None:
            self.audio_scheduler.set_shift(self.AUDIO_SCHEDULER_SHIFT)

    def prepare_request(self, req):
        if self.workflow != "ref2va":
            return super().prepare_request(req)
        req.prepared_inputs["references"] = load_references(req.params)
        if (req.params.height is None) != (req.params.width is None):
            raise ValueError("MiniMax-H3 height and width must be set together.")
        if req.params.height is None:
            req.params.height, req.params.width = resolve_canvas_size(16, 9)

    def _request_conditions(self, req):
        if self.workflow != "ref2va":
            return super()._request_conditions(req)
        prepared = getattr(req, "prepared_inputs", {})
        refs = prepared["references"] if "references" in prepared else load_references(req.params)
        return dict(
            references=refs,
            keyframes=prepared.get("keyframes"),
            keyframe_anchors=prepared.get("keyframe_anchors"),
        )

    def _reference_conditioning(
        self, references, prompt, height, width, num_frames, keyframes, generator
    ):
        if self.workflow != "ref2va":
            if references:
                raise ValueError(
                    "Reference conditioning requires pipeline_config workflow='ref2va'."
                )
            return None
        if keyframes:
            raise ValueError("Ref2VA accepts references, not first/last keyframes.")
        return prepare_references(
            self, references or [], prompt, height, width, num_frames, generator
        )
