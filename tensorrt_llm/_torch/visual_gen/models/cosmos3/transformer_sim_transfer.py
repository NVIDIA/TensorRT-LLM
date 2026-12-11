# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-License-Identifier: Apache-2.0
"""Single-frame causal generation for Cosmos3-Nano-Sim-Transfer."""

import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig

from .transformer_cosmos3 import (
    Cosmos3VFMTransformer,
    TimestepEmbedder,
    compute_mrope_position_ids_text,
    compute_mrope_position_ids_vision,
    qwen3_apply_rotary_pos_emb,
)

LayerKV = list[tuple[torch.Tensor, torch.Tensor]]


class TransferHistory:
    """Request-local paired control/RGB KV, bounded in latent frames.

    The window includes sinks and the current pair. Text KV is separate.
    Eviction never changes absolute RoPE positions.
    """

    def __init__(self, window_frames: int, sink_frames: int, tokens_per_frame: int) -> None:
        if window_frames < 1 or not 0 <= sink_frames < window_frames:
            raise ValueError("Require window_frames > sink_frames >= 0")
        self.sink_tokens = 2 * sink_frames * tokens_per_frame
        self.recent_tokens = 2 * (window_frames - sink_frames - 1) * tokens_per_frame
        self.layers: LayerKV | None = None

    def trim(self) -> None:
        if self.layers is None:
            return
        limit = self.sink_tokens + self.recent_tokens
        if self.layers[0][0].shape[1] <= limit:
            return

        def retain(x: torch.Tensor) -> torch.Tensor:
            # -0 selects the entire tensor, so explicitly handle an empty tail.
            tail = x[:, -self.recent_tokens :] if self.recent_tokens else x[:, :0]
            return torch.cat((x[:, : self.sink_tokens], tail), dim=1)

        self.layers = [(retain(k), retain(v)) for k, v in self.layers]

    def append(self, current: LayerKV) -> None:
        if self.layers is None:
            self.layers = current
        else:
            self.layers = [
                (torch.cat((k, ck), dim=1), torch.cat((v, cv), dim=1))
                for (k, v), (ck, cv) in zip(self.layers, current, strict=True)
            ]


class Cosmos3SimTransferTransformer(Cosmos3VFMTransformer):
    def __init__(self, model_config: DiffusionModelConfig) -> None:
        if model_config.torch_dtype != torch.bfloat16:
            raise ValueError("Sim-Transfer currently requires BF16 weights and activations")
        mapping = model_config.visual_gen_mapping
        if mapping.world_size != 1:
            raise ValueError("Sim-Transfer currently requires a single GPU")
        super().__init__(model_config)
        # Construct the sinusoidal frequencies in FP32 (casting rounded BF16
        # frequencies after construction would not recover the trained values).
        self.time_embedder = TimestepEmbedder(self.hidden_size, target_dtype=torch.float32)

    def encode_text(self, text_ids: torch.Tensor) -> LayerKV:
        positions, _ = compute_mrope_position_ids_text(text_ids.shape[1], 0)
        dummy = self.vae2llm.weight
        cos, sin = self.language_model.rotary_emb(dummy, positions[:, None].to(text_ids.device))
        return self.language_model(
            text_ids, torch.ones_like(text_ids), (cos.unsqueeze(2), sin.unsqueeze(2))
        )

    def forward_frame(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        *,
        text_kv: LayerKV,
        history: TransferHistory,
        frame_index: int,
        fps: float,
        clean: bool,
    ) -> tuple[torch.Tensor, LayerKV]:
        """Predict velocity and current KV for BF16 latents shaped [1, C, 1, H, W]."""
        if latents.ndim != 5 or latents.shape[0] != 1 or latents.shape[2] != 1:
            raise ValueError("Sim-Transfer requires one latent frame per forward")
        _, _, _, height, width = latents.shape
        gh, gw, _, _ = self._pad_to_patch_size(height, width)
        hidden = self.vae2llm(self.patchify(latents, 1, height, width))
        if not clean:
            time = self.time_embedder((timestep.reshape(1) * self.timestep_scale).float())
            hidden = hidden + time.to(hidden.dtype)[:, None]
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
        cos, sin = self.language_model.rotary_emb(hidden, positions[:, None].to(hidden.device))
        cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
        current = []
        for i, layer in enumerate(self.gen_layers):
            attn = layer.cross_attention
            q, k, v = attn.get_qkv(layer.input_layernorm(hidden))
            shape = (1, hidden.shape[1], -1, attn.head_dim)
            q, k, v = q.reshape(shape), k.reshape(shape), v.reshape(shape)
            q, k = attn.apply_qk_norm(q, k)
            q, k = qwen3_apply_rotary_pos_emb(q, k, cos, sin)
            current.append((k, v))
            keys, values = [text_kv[i][0]], [text_kv[i][1]]
            if history.layers is not None:
                keys.append(history.layers[i][0])
                values.append(history.layers[i][1])
            keys.append(k)
            values.append(v)
            out = attn._attn_impl(
                q,
                torch.cat(keys, dim=1),
                torch.cat(values, dim=1),
                attention_mask=PredefinedAttentionMask.FULL,
            )
            hidden = hidden + attn.to_out[0](out)
            normed = layer.post_attention_layernorm(hidden)
            hidden = hidden + layer.mlp(normed.reshape(-1, self.hidden_size)).reshape_as(hidden)
        output = self.llm2vae(self.norm_moe_gen(hidden))
        return self.unpatchify(output, 1, height, width), current
