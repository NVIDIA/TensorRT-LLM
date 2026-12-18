# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-License-Identifier: Apache-2.0
# Reference: vllm-project/vllm-omni at 4f62d6809d8082040aa79d18c8d44f3bab3e833b
# vllm_omni/diffusion/models/cosmos3_nano_sim_bimanual/transformer_cosmos3_nano_sim_transfer.py
"""Single-frame causal generation for Cosmos3-Nano-Sim-Transfer."""

import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig

from .parameter_resolver import _check_window
from .transformer_cosmos3 import (
    Cosmos3VFMTransformer,
    TimestepEmbedder,
    compute_mrope_position_ids_text,
    compute_mrope_position_ids_vision,
    qwen3_apply_rotary_pos_emb,
)

LayerKV = list[tuple[torch.Tensor, torch.Tensor]]


class TransferCopySite(device_copy.CopySiteEnum):
    """Eager KV-buffer writes; every destination is read by the next attention call."""

    TEXT = ("cosmos3.sim_transfer.text", device_copy.Direction.D2D)
    STAGE = ("cosmos3.sim_transfer.stage", device_copy.Direction.D2D)
    EVICT = ("cosmos3.sim_transfer.evict", device_copy.Direction.D2D)
    COMMIT = ("cosmos3.sim_transfer.commit", device_copy.Direction.D2D)


class TransferHistory:
    """Request-local paired control/RGB KV, bounded in latent frames.

    The window includes sinks and the current pair. Text KV is separate.
    Eviction never changes absolute RoPE positions.
    """

    def __init__(
        self,
        window_frames: int,
        sink_frames: int,
        tokens_per_frame: int,
        max_frames: int | None = None,
    ) -> None:
        """Initialize storage limits for paired control/RGB history.

        Args:
            window_frames: Maximum retained latent-frame pairs, including the current pair.
            sink_frames: Initial latent-frame pairs retained during eviction.
            tokens_per_frame: Spatial tokens in one control or RGB latent frame.
            max_frames: Request latent-frame count. None reserves the full window.
        """
        if any(isinstance(n, bool) or not isinstance(n, int) for n in (window_frames, sink_frames)):
            raise ValueError("History window and sink count must be integers")
        _check_window(window_frames, sink_frames)
        if max_frames is not None and (
            isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1
        ):
            raise ValueError("History max_frames must be a positive integer")
        allocated_frames = window_frames if max_frames is None else min(window_frames, max_frames)
        self.sink_tokens = 2 * sink_frames * tokens_per_frame
        self.recent_tokens = 2 * (window_frames - sink_frames - 1) * tokens_per_frame
        self.capacity = 2 * allocated_frames * tokens_per_frame
        self._buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._text_tokens = 0
        self._length = 0

    @property
    def layers(self) -> LayerKV | None:
        """Views of the committed control/RGB history, excluding text and scratch KV."""
        if not self._buffers:
            return None
        start, end = self._text_tokens, self._text_tokens + self._length
        return [(k[:, start:end], v[:, start:end]) for k, v in self._buffers.values()]

    def _buffer(
        self,
        index: int,
        current: tuple[torch.Tensor, torch.Tensor],
        text: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if index not in self._buffers:
            text_tokens = 0 if text is None else text[0].shape[1]
            self._text_tokens = text_tokens
            allocated = []
            for component, tensor in enumerate(current):
                shape = list(tensor.shape)
                shape[1] = text_tokens + self.capacity
                buffer = tensor.new_empty(shape)
                if text is not None:
                    device_copy.copy(
                        TransferCopySite.TEXT, buffer[:, :text_tokens], text[component]
                    )
                allocated.append(buffer)
            self._buffers[index] = (allocated[0], allocated[1])
        return self._buffers[index]

    def keys_values(
        self,
        index: int,
        text: tuple[torch.Tensor, torch.Tensor],
        current: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage current KV after committed history without committing noisy tokens."""
        buffers = self._buffer(index, current, text)
        start = self._text_tokens + self._length
        end = start + current[0].shape[1]
        for buffer, tensor in zip(buffers, current, strict=True):
            device_copy.copy(TransferCopySite.STAGE, buffer[:, start:end], tensor)
        return buffers[0][:, :end], buffers[1][:, :end]

    def trim(self) -> None:
        """Evict once per frame; denoising steps reuse the same contiguous KV storage."""
        limit = self.sink_tokens + self.recent_tokens
        if self._length <= limit:
            return
        start = self._text_tokens + self.sink_tokens
        tail = self._text_tokens + self._length - self.recent_tokens
        for buffers in self._buffers.values():
            for buffer in buffers:
                device_copy.copy(
                    TransferCopySite.EVICT,
                    buffer[:, start : start + self.recent_tokens],
                    buffer[:, tail : tail + self.recent_tokens].clone(),
                )
        self._length = limit

    def append(self, current: LayerKV) -> None:
        """Commit a clean control or generated frame; text and noisy scratch stay separate."""
        count = current[0][0].shape[1]
        if self._length + count > self.capacity:
            raise ValueError("Trim the history before appending a new frame pair")
        for index, pair in enumerate(current):
            buffers = self._buffer(index, pair)
            start = self._text_tokens + self._length
            for buffer, tensor in zip(buffers, pair, strict=True):
                device_copy.copy(TransferCopySite.COMMIT, buffer[:, start : start + count], tensor)
        self._length += count


class Cosmos3SimTransferTransformer(Cosmos3VFMTransformer):
    def __init__(self, model_config: DiffusionModelConfig) -> None:
        mapping = model_config.visual_gen_mapping
        if mapping is not None and mapping.world_size != 1:
            raise ValueError("Sim-Transfer currently requires a single GPU")
        super().__init__(model_config)
        # Construct the sinusoidal frequencies in FP32 (casting rounded BF16
        # frequencies after construction would not recover the trained values).
        self.time_embedder = TimestepEmbedder(self.hidden_size, target_dtype=torch.float32)

    def encode_text(self, text_ids: torch.Tensor) -> LayerKV:
        """Encode the prompt into per-layer text keys and values.

        Args:
            text_ids: Integer token IDs shaped [1, sequence_length] on the model device.

        Returns:
            BF16 key/value pairs shaped [1, sequence_length, kv_heads, head_dim] for each generation layer.
        """
        positions, _ = compute_mrope_position_ids_text(text_ids.shape[1], 0)
        dummy = self.vae2llm.weight
        cos, sin = self.language_model.rotary_emb(dummy, positions[:, None].to(text_ids.device))
        return self.language_model(
            text_ids, torch.ones_like(text_ids), (cos.unsqueeze(2), sin.unsqueeze(2))
        )

    def forward_frame(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor | None,
        *,
        text_kv: LayerKV,
        history: TransferHistory,
        frame_index: int,
        fps: float,
        clean: bool,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor | None, LayerKV]:
        """Predict velocity and current KV for BF16 latents shaped [1, C, 1, H, W]."""
        if latents.ndim != 5 or latents.shape[0] != 1 or latents.shape[2] != 1:
            raise ValueError("Sim-Transfer requires one latent frame per forward")
        _, _, _, height, width = latents.shape
        hidden = self.vae2llm(self.patchify(latents, 1, height, width))
        if not clean:
            if timestep is None:
                raise ValueError("Noisy frames require a timestep")
            time = self.time_embedder((timestep.reshape(1) * self.timestep_scale).float())
            hidden = hidden + time.to(hidden.dtype)[:, None]
        if rope is None:
            rope = self.frame_rope(latents, text_kv, frame_index, fps)
        cos, sin = rope
        current = []
        for i, layer in enumerate(self.gen_layers):
            attn = layer.cross_attention
            q, k, v = attn.get_qkv(layer.input_layernorm(hidden))
            shape = (1, hidden.shape[1], -1, attn.head_dim)
            q, k, v = q.reshape(shape), k.reshape(shape), v.reshape(shape)
            q, k = attn.apply_qk_norm(q, k)
            q, k = qwen3_apply_rotary_pos_emb(q, k, cos, sin)
            current.append((k, v))
            keys, values = history.keys_values(i, text_kv[i], (k, v))
            if clean and i + 1 == len(self.gen_layers):
                return None, current
            out = attn._attn_impl(
                q,
                keys,
                values,
                attention_mask=PredefinedAttentionMask.FULL,
            )
            hidden = hidden + attn.to_out[0](out)
            normed = layer.post_attention_layernorm(hidden)
            hidden = hidden + layer.mlp(normed.reshape(-1, self.hidden_size)).reshape_as(hidden)
        output = self.llm2vae(self.norm_moe_gen(hidden))
        return self.unpatchify(output, 1, height, width), current

    def frame_rope(
        self, latents: torch.Tensor, text_kv: LayerKV, frame_index: int, fps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Absolute rotary positions shared by every forward of one latent frame."""
        gh, gw, _, _ = self._pad_to_patch_size(*latents.shape[-2:])
        positions, _ = compute_mrope_position_ids_vision(
            1,
            gh,
            gw,
            temporal_offset=text_kv[0][0].shape[1] + self.unified_3d_mrope_temporal_modality_margin,
            fps=fps,
            base_fps=self.base_fps,
            temporal_compression_factor=self.temporal_compression_factor,
            enable_fps_modulation=self.enable_fps_modulation,
            start_frame_offset=frame_index,
        )
        cos, sin = self.language_model.rotary_emb(latents, positions[:, None].to(latents.device))
        cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
        return cos, sin
