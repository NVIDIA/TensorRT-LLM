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

"""MiniMax-H3 packed audio-video diffusion transformer."""

from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import TokenShardedTP
from tensorrt_llm._torch.visual_gen.utils import Modality
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import AttentionConfig, VCQuantAttentionConfig

from ....catalog.attention import KeyPadding
from ..ops.adaln import gate_res_norm_mod as h3_gate_res_norm_mod
from ..ops.adaln import gate_res_norm_mod_ext as h3_gate_res_norm_mod_ext
from ..ops.adaln import gate_res_norm_mod_final as h3_gate_res_norm_mod_final
from ..ops.adaln import h3_adaln_supported
from ..ops.adaln import norm_mod as h3_norm_mod
from ..ops.vsa import H3VSAMetadata
from ..weights import load_transformer_weights, map_runtime_lora_names
from .attention import (
    MiniMaxH3Attention,
    MiniMaxH3RotaryPosEmbed,
    MiniMaxH3VSAAttention,
    _dense_attention_model_config,
)
from .attention_adapters import (
    H3AttentionRuntime,
    H3PaddingDelivery,
    H3StepContext,
    key_padding,
    padding_delivery,
    takes_step_context,
    takes_token_tags,
    vc_smooth_phase,
)
from .linear import Linear
from .mlp import GatedMLP
from .norm import RMSNorm
from .rank_local_projections import can_unembed_local_rows, embed_local_rows, unembed_local_rows
from .sequence_sharder import H3SequenceSharder, shard_dit_inputs, shard_refiner_inputs

MINIMAX_H3_MODALITY_NUM = 3


def takes_key_padding_mask(attention_config: AttentionConfig) -> bool:
    return key_padding(attention_config) is not KeyPadding.NONE


@dataclass
class MiniMaxH3TransformerOutput:
    """Velocity predictions for packed video and audio rows."""

    sample: torch.Tensor
    audio_sample: torch.Tensor


def _tensor_version(t: torch.Tensor) -> int | None:
    if t.is_inference():
        return None
    try:
        return t._version
    except RuntimeError:
        return None


@dataclass
class MiniMaxH3LayoutInfo:
    """Pre-validated request-static packed-sequence layout metadata.

    Hoists per-step ``token_tags``/``timestep_indices`` range checks and padding scans
    out of the denoising loop and detects contiguous T2VA/FL2VA segments so packing
    and output slicing avoid ``new_zeros`` + ``index_copy`` + full-sequence casts.
    """

    sequence_length: int
    token_tags: torch.Tensor
    token_tags_version: int | None
    token_tags_nonneg: torch.Tensor
    video_indices: torch.Tensor
    video_indices_version: int | None
    audio_indices: torch.Tensor
    audio_indices_version: int | None
    text_indices: torch.Tensor
    text_indices_version: int | None
    has_existing_padding: bool
    valid_seq_len_if_padded: Optional[int]
    has_interior_padding: bool
    pack_kind: Optional[str]
    n_text: int
    n_audio: int
    n_video: int
    n_cond_video: int
    validated_timesteps: dict[
        tuple[int, int], tuple[torch.Tensor, torch.Tensor, int | None, int | None]
    ]
    adaln_indices_i32: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)

    def matches_layout(
        self,
        sequence_length: int,
        token_tags: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
    ) -> bool:
        return (
            self.sequence_length == sequence_length
            and token_tags is self.token_tags
            and _tensor_version(token_tags) == self.token_tags_version
            and video_indices is self.video_indices
            and _tensor_version(video_indices) == self.video_indices_version
            and audio_indices is self.audio_indices
            and _tensor_version(audio_indices) == self.audio_indices_version
            and text_indices is self.text_indices
            and _tensor_version(text_indices) == self.text_indices_version
        )

    def has_validated_timesteps(
        self, timestep_indices: torch.Tensor, conditioning_timesteps: torch.Tensor
    ) -> bool:
        entry = self.validated_timesteps.get((id(timestep_indices), id(conditioning_timesteps)))
        if entry is None:
            return False
        ts_idx, cond_ts, idx_ver, cond_ver = entry
        return (
            timestep_indices is ts_idx
            and conditioning_timesteps is cond_ts
            and _tensor_version(timestep_indices) == idx_ver
            and _tensor_version(conditioning_timesteps) == cond_ver
        )

    def get_adaln_indices_i32(
        self, timestep_indices: torch.Tensor, conditioning_timesteps: torch.Tensor
    ) -> Optional[torch.Tensor]:
        if not self.has_validated_timesteps(timestep_indices, conditioning_timesteps):
            return None
        return self.adaln_indices_i32.get((id(timestep_indices), id(conditioning_timesteps)))


def _is_contiguous_arange(indices_cpu: torch.Tensor, start: int, length: int) -> bool:
    if indices_cpu.ndim != 1 or indices_cpu.numel() != length:
        return False
    if length == 0:
        return True
    return bool(
        torch.equal(indices_cpu, torch.arange(start, start + length, dtype=indices_cpu.dtype))
    )


def _detect_contiguous_pack_layout(
    sequence_length: int,
    has_existing_padding: bool,
    cpu_video_indices: torch.Tensor,
    cpu_audio_indices: torch.Tensor,
    cpu_text_indices: torch.Tensor,
    num_condition_video_rows: int = 0,
) -> tuple[Optional[str], int, int, int, int]:
    n_text = int(cpu_text_indices.numel())
    n_audio = int(cpu_audio_indices.numel())
    n_video = int(cpu_video_indices.numel())
    if has_existing_padding or n_text + n_audio + n_video != sequence_length:
        return None, n_text, n_audio, n_video, 0
    if (
        _is_contiguous_arange(cpu_text_indices, 0, n_text)
        and _is_contiguous_arange(cpu_audio_indices, n_text, n_audio)
        and _is_contiguous_arange(cpu_video_indices, n_text + n_audio, n_video)
    ):
        return "t2va", n_text, n_audio, n_video, 0
    if 0 < num_condition_video_rows <= n_video:
        c = num_condition_video_rows
        if (
            _is_contiguous_arange(cpu_text_indices, 0, n_text)
            and _is_contiguous_arange(cpu_video_indices[:c], n_text, c)
            and _is_contiguous_arange(cpu_audio_indices, n_text + c, n_audio)
            and _is_contiguous_arange(cpu_video_indices[c:], n_text + c + n_audio, n_video - c)
        ):
            return "fl2va", n_text, n_audio, n_video, c
    return None, n_text, n_audio, n_video, 0


@dataclass
class MiniMaxH3StaticContext:
    """Lossless request-static transformer inputs reusable across denoise steps."""

    text_embeds: torch.Tensor
    rotary_emb: tuple[torch.Tensor, torch.Tensor]
    layout_info: Optional[MiniMaxH3LayoutInfo] = None

    @property
    def sequence_length(self) -> int:
        """Return the packed sequence length represented by the cached RoPE."""

        return self.rotary_emb[0].shape[0]


@dataclass
class MiniMaxH3StepAdaLN:
    """Precomputed AdaLN modulation tables for one denoising step."""

    temb: torch.Tensor
    block_mods: tuple[torch.Tensor, ...]
    norm_out_mod: torch.Tensor


def _norm_2d(norm: RMSNorm, hidden_states: torch.Tensor) -> torch.Tensor:
    """Flatten packed rows to select the CTA-per-row RMSNorm kernel."""
    shape = hidden_states.shape
    return norm(hidden_states.reshape(-1, shape[-1])).view(shape)


class MiniMaxH3AdaLayerNormModulation(nn.Module):
    """Produce six AdaLN vectors for every ``(timestep, modality)`` pair."""

    def __init__(
        self,
        time_embed_dim: int,
        hidden_size: int,
        model_config: DiffusionModelConfig,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = Linear(
            time_embed_dim,
            6 * hidden_size * MINIMAX_H3_MODALITY_NUM,
            bias=True,
            dtype=model_config.torch_dtype,
            mapping=model_config.mapping,
            quant_config=model_config.quant_config,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            tensor_parallel_mode=None,
            reduce_output=False,
        )

    def table(self, temb: torch.Tensor) -> torch.Tensor:
        """Return the modulation table ``[n_t * 3, 6 * hidden_size]``.

        One row per ``(timestep, modality)`` pair; the six column blocks are
        shift, scale and gate for attention, then shift, scale and gate for the MLP.
        """
        temb = self.linear(F.silu(temb).to(self.linear.dtype))
        return temb.view(-1, 6 * self.hidden_size)

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.table(temb).chunk(6, dim=-1)


class MiniMaxH3AdaLayerNormOut(nn.Module):
    """Final per-timestep shift/scale RMSNorm."""

    def __init__(
        self,
        hidden_size: int,
        time_embed_dim: int,
        eps: float,
        model_config: DiffusionModelConfig,
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(
            hidden_size=hidden_size, eps=eps, dtype=model_config.torch_dtype, has_weights=True
        )
        self.linear = Linear(
            time_embed_dim,
            2 * hidden_size,
            bias=True,
            dtype=model_config.torch_dtype,
            mapping=model_config.mapping,
            quant_config=model_config.quant_config,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            tensor_parallel_mode=None,
            reduce_output=False,
        )
        self._fused_adaln = model_config.extra_attrs.get(
            "workflow", "fl2va"
        ) != "ref2va" and h3_adaln_supported(hidden_size, model_config.torch_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        timestep_indices: torch.Tensor,
        precomputed_mod: Optional[torch.Tensor] = None,
        *,
        prev_residual_add: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        mod_out = (
            precomputed_mod
            if precomputed_mod is not None
            else self.linear(F.silu(temb).to(self.linear.dtype))
        )
        if prev_residual_add is not None:
            prev_ff, prev_gate, adaln_indices = prev_residual_add
            if h3_gate_res_norm_mod_final.can_use(
                enabled=self._fused_adaln,
                hidden_states=hidden_states,
                norm_weight=self.norm.weight,
                mod_out=mod_out,
            ):
                idx = (
                    timestep_indices
                    if timestep_indices.is_contiguous()
                    else timestep_indices.contiguous()
                )
                gate_idx = (
                    adaln_indices if adaln_indices.is_contiguous() else adaln_indices.contiguous()
                )
                return h3_gate_res_norm_mod_final(
                    hidden_states,
                    prev_ff,
                    prev_gate,
                    self.norm.weight,
                    mod_out,
                    gate_idx,
                    idx,
                    self.norm.variance_epsilon,
                    1,
                    0,
                )
            hidden_states = hidden_states + prev_gate.index_select(0, adaln_indices) * prev_ff
        elif h3_norm_mod.can_use(
            enabled=self._fused_adaln,
            hidden_states=hidden_states,
            norm_weight=self.norm.weight,
            mod_out=mod_out,
        ):
            idx = (
                timestep_indices
                if timestep_indices.is_contiguous()
                else timestep_indices.contiguous()
            )
            return h3_norm_mod(
                hidden_states,
                self.norm.weight,
                mod_out,
                idx,
                self.norm.variance_epsilon,
                1,
                0,
            )
        shift, scale = mod_out.chunk(2, dim=-1)
        hidden_states = _norm_2d(self.norm, hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )


class MiniMaxH3TokenRefinerBlock(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
        model_config: DiffusionModelConfig,
        layer_idx: int,
        fuse_bf16_gate_up_swiglu: bool = False,
        attention_runtime: H3AttentionRuntime | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(
            hidden_size=hidden_size, eps=norm_eps, dtype=model_config.torch_dtype, has_weights=True
        )
        dense_config = _dense_attention_model_config(model_config)
        self._takes_token_tags = takes_token_tags(dense_config.attention)
        self.attn = MiniMaxH3Attention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            qk_norm_eps=qk_norm_eps,
            model_config=dense_config,
            layer_idx=layer_idx,
            module_name=f"token_refiner.refiner_blocks.{layer_idx}.attn",
            attention_runtime=attention_runtime,
        )
        self.norm2 = RMSNorm(
            hidden_size=hidden_size, eps=norm_eps, dtype=model_config.torch_dtype, has_weights=True
        )
        self.ff = GatedMLP(
            hidden_size=hidden_size,
            intermediate_size=ffn_dim,
            bias=False,
            dtype=model_config.torch_dtype,
            config=model_config,
            layer_idx=layer_idx,
            reduce_output=model_config.mapping.tp_size > 1,
            fuse_bf16_gate_up_swiglu=fuse_bf16_gate_up_swiglu,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        valid_seq_len: Optional[int] = None,
        step_context: H3StepContext | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            _norm_2d(self.norm1, hidden_states),
            key_padding_mask=key_padding_mask,
            valid_seq_len=valid_seq_len,
            token_tags=Modality.TEXT if self._takes_token_tags else None,
            step_context=step_context,
        )
        residual = hidden_states
        hidden_states = _norm_2d(self.norm2, hidden_states)
        hidden_states = self.ff(hidden_states.reshape(-1, hidden_states.shape[-1])).reshape_as(
            hidden_states
        )
        return residual + hidden_states


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        num_layers: int,
        norm_eps: float,
        qk_norm_eps: float,
        final_norm_eps: float,
        model_config: DiffusionModelConfig,
        fuse_bf16_gate_up_swiglu: bool = False,
        attention_runtime: H3AttentionRuntime | None = None,
        token_tp: TokenShardedTP | None = None,
    ) -> None:
        super().__init__()
        dense_attention = _dense_attention_model_config(model_config).attention
        self._padding_delivery = padding_delivery(dense_attention)
        self._takes_step_context = takes_step_context(dense_attention)
        self.sharder = H3SequenceSharder(
            model_config.visual_gen_mapping,
            num_attention_heads=num_attention_heads,
            token_tp=token_tp,
        )
        self.refiner_blocks = nn.ModuleList(
            [
                MiniMaxH3TokenRefinerBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    ffn_dim=ffn_dim,
                    norm_eps=norm_eps,
                    qk_norm_eps=qk_norm_eps,
                    model_config=model_config,
                    layer_idx=layer_idx,
                    fuse_bf16_gate_up_swiglu=fuse_bf16_gate_up_swiglu,
                    attention_runtime=attention_runtime,
                )
                for layer_idx in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(
            hidden_size=hidden_size,
            eps=final_norm_eps,
            dtype=model_config.torch_dtype,
            has_weights=True,
        )

    @property
    def _supports_key_padding_mask(self) -> bool:
        return self._padding_delivery is not H3PaddingDelivery.NONE

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        step_context: H3StepContext | None = None,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        self.sharder.begin(hidden_states.shape[0], seq_len)
        hidden_states, key_padding_mask, valid_seq_len = shard_refiner_inputs(
            hidden_states, self.sharder, self._padding_delivery
        )
        block_step_context = step_context if self._takes_step_context else None
        for block in self.refiner_blocks:
            hidden_states = block(
                hidden_states,
                key_padding_mask=key_padding_mask,
                valid_seq_len=valid_seq_len,
                step_context=block_step_context,
            )
        hidden_states = _norm_2d(self.final_norm, hidden_states)
        return self.sharder.gather(hidden_states, dim=1, unpad_to=seq_len)


def trunk_attention_for(model_config: DiffusionModelConfig) -> type[MiniMaxH3Attention]:
    sparse = model_config.attention.sparse_attention_config
    return (
        MiniMaxH3VSAAttention
        if sparse is not None and sparse.algorithm == "vsa"
        else MiniMaxH3Attention
    )


class MiniMaxH3TransformerBlock(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        time_embed_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
        model_config: DiffusionModelConfig,
        layer_idx: int,
        attention_cls: type[MiniMaxH3Attention] | None = None,
        fuse_bf16_gate_up_swiglu: bool = False,
        attention_runtime: H3AttentionRuntime | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(
            hidden_size=hidden_size, eps=norm_eps, dtype=model_config.torch_dtype, has_weights=True
        )
        if attention_cls is None:
            attention_cls = trunk_attention_for(model_config)
        self.attn = attention_cls(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            qk_norm_eps=qk_norm_eps,
            model_config=model_config,
            layer_idx=layer_idx,
            module_name=f"transformer_blocks.{layer_idx}.attn",
            attention_runtime=attention_runtime,
        )
        self.norm2 = RMSNorm(
            hidden_size=hidden_size, eps=norm_eps, dtype=model_config.torch_dtype, has_weights=True
        )
        self.ff = GatedMLP(
            hidden_size=hidden_size,
            intermediate_size=ffn_dim,
            bias=False,
            dtype=model_config.torch_dtype,
            config=model_config,
            layer_idx=layer_idx,
            reduce_output=model_config.mapping.tp_size > 1,
            fuse_bf16_gate_up_swiglu=fuse_bf16_gate_up_swiglu,
        )
        self.adaln_proj = MiniMaxH3AdaLayerNormModulation(
            time_embed_dim=time_embed_dim,
            hidden_size=hidden_size,
            model_config=model_config,
        )
        self._fused_adaln = h3_adaln_supported(hidden_size, model_config.torch_dtype)

    def _can_use_fused_adaln(self, hidden_states: torch.Tensor) -> bool:
        """Return True when this block's fused AdaLN sequence can run on ``hidden_states``."""
        return h3_norm_mod.can_use(
            enabled=self._fused_adaln,
            hidden_states=hidden_states,
            norm_weight=getattr(self.norm1, "weight", None),
        ) and h3_gate_res_norm_mod.can_use(
            enabled=self._fused_adaln,
            hidden_states=hidden_states,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        key_padding_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        valid_seq_len: Optional[int] = None,
        vsa_metadata: H3VSAMetadata | None = None,
        token_tags: Optional[torch.Tensor] = None,
        precomputed_mod: Optional[torch.Tensor] = None,
        prev_ff_output: Optional[torch.Tensor] = None,
        prev_gate_mlp: Optional[torch.Tensor] = None,
        defer_mlp_residual: bool = False,
        *,
        step_context: H3StepContext | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._can_use_fused_adaln(hidden_states):
            return self._forward_fused_adaln(
                hidden_states,
                temb,
                adaln_indices,
                rotary_emb,
                key_padding_mask,
                timestep,
                valid_seq_len,
                vsa_metadata,
                token_tags,
                step_context=step_context,
                precomputed_mod=precomputed_mod,
                prev_ff_output=prev_ff_output,
                prev_gate_mlp=prev_gate_mlp,
                defer_mlp_residual=defer_mlp_residual,
            )
        if prev_ff_output is not None:
            if prev_gate_mlp is None:
                raise ValueError("prev_gate_mlp is required when prev_ff_output is provided.")
            hidden_states = (
                hidden_states + prev_gate_mlp.index_select(0, adaln_indices) * prev_ff_output
            )
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            precomputed_mod.chunk(6, dim=-1)
            if precomputed_mod is not None
            else self.adaln_proj(temb)
        )

        residual = hidden_states
        norm_hidden_states = _norm_2d(self.norm1, hidden_states)
        norm_hidden_states = norm_hidden_states * (
            1.0 + scale_msa.index_select(0, adaln_indices)
        ) + shift_msa.index_select(0, adaln_indices)
        hidden_states = residual + gate_msa.index_select(0, adaln_indices) * self.attn(
            norm_hidden_states,
            rotary_emb,
            key_padding_mask,
            timestep,
            valid_seq_len,
            vsa_metadata=vsa_metadata,
            token_tags=token_tags,
            step_context=step_context,
        )

        residual = hidden_states
        norm_hidden_states = _norm_2d(self.norm2, hidden_states)
        norm_hidden_states = norm_hidden_states * (
            1.0 + scale_mlp.index_select(0, adaln_indices)
        ) + shift_mlp.index_select(0, adaln_indices)
        ff_output = self.ff(
            norm_hidden_states.reshape(-1, norm_hidden_states.shape[-1])
        ).reshape_as(norm_hidden_states)
        if defer_mlp_residual:
            return residual, ff_output, gate_mlp
        return residual + gate_mlp.index_select(0, adaln_indices) * ff_output

    def _forward_fused_adaln(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        timestep: Optional[torch.Tensor],
        valid_seq_len: Optional[int],
        vsa_metadata: H3VSAMetadata | None,
        token_tags: Optional[torch.Tensor],
        *,
        step_context: H3StepContext | None = None,
        precomputed_mod: Optional[torch.Tensor] = None,
        prev_ff_output: Optional[torch.Tensor] = None,
        prev_gate_mlp: Optional[torch.Tensor] = None,
        defer_mlp_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_size = hidden_states.shape[-1]
        mod = precomputed_mod if precomputed_mod is not None else self.adaln_proj.table(temb)
        if prev_ff_output is not None:
            if prev_gate_mlp is None:
                raise ValueError("prev_gate_mlp is required when prev_ff_output is provided.")
            hidden_states, norm_hidden_states = h3_gate_res_norm_mod_ext(
                hidden_states,
                prev_ff_output,
                prev_gate_mlp,
                self.norm1.weight,
                mod,
                adaln_indices,
                self.norm1.variance_epsilon,
                1,
                0,
            )
        else:
            norm_hidden_states = h3_norm_mod(
                hidden_states,
                self.norm1.weight,
                mod,
                adaln_indices,
                self.norm1.variance_epsilon,
                1,
                0,
            )
        attn_output = self.attn(
            norm_hidden_states,
            rotary_emb,
            key_padding_mask,
            timestep,
            valid_seq_len,
            vsa_metadata=vsa_metadata,
            token_tags=token_tags,
            step_context=step_context,
        )
        hidden_states, norm_hidden_states = h3_gate_res_norm_mod(
            hidden_states,
            attn_output,
            self.norm2.weight,
            mod,
            adaln_indices,
            self.norm2.variance_epsilon,
            2,
            4,
            3,
        )
        ff_output = self.ff(
            norm_hidden_states.reshape(-1, norm_hidden_states.shape[-1])
        ).reshape_as(norm_hidden_states)
        gate_mlp = mod[:, 5 * hidden_size : 6 * hidden_size]
        if defer_mlp_residual:
            return hidden_states, ff_output, gate_mlp
        return hidden_states + gate_mlp.index_select(0, adaln_indices) * ff_output


def _supports_xblk_adaln(block: nn.Module) -> bool:
    """True when ``block`` (eager or torch.compile-wrapped) supports cross-block AdaLN carry."""
    orig = getattr(block, "_orig_mod", block)
    return isinstance(orig, MiniMaxH3TransformerBlock) and bool(orig._fused_adaln)


class MiniMaxH3Transformer3DModel(BaseDiffusionModel):
    """MiniMax-H3's packed single-stream joint audio-video transformer.

    Args:
        model_config: VisualGen configuration containing the checkpoint
            architecture, dtype, distributed mapping, and loading settings.
        attention_cls: Optional trunk attention class overriding ``MiniMaxH3Attention``.
        attention_runtime: Optional pipeline-owned ``H3AttentionRuntime`` shared across
            transformer blocks and variants; creates a local runtime when omitted.
        token_tp: Optional pipeline-owned token-sharded TP transport.
    """

    map_runtime_lora_names = staticmethod(map_runtime_lora_names)
    _supports_token_sharded_tp = True
    sharder: H3SequenceSharder

    @property
    def _supports_key_padding_mask(self) -> bool:
        return self._padding_delivery is not H3PaddingDelivery.NONE

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        *,
        attention_cls: type[MiniMaxH3Attention] | None = None,
        attention_runtime: H3AttentionRuntime | None = None,
        token_tp: TokenShardedTP | None = None,
    ) -> None:
        if model_config.parallel.token_sharded_tp and attention_cls is MiniMaxH3VSAAttention:
            raise NotImplementedError("FastH3 VSA does not support token-sharded TP.")
        super().__init__(model_config)
        padding = key_padding(model_config.attention)
        self._padding_delivery = padding_delivery(model_config.attention)
        self._requires_trailing_padding = padding is KeyPadding.PREFIX
        self._takes_token_tags = takes_token_tags(model_config.attention)
        self._takes_step_context = takes_step_context(model_config.attention)
        quant_algo = model_config.quant_config.quant_algo
        if model_config.parallel.token_sharded_tp and quant_algo not in (
            None,
            QuantAlgo.FP8_BLOCK_SCALES,
        ):
            raise NotImplementedError(
                "H3 token-sharded TP supports BF16 or FP8_BLOCK_SCALES projections; "
                "per-tensor activation quantization must exclude padded rows."
            )
        dynamic_weights = model_config.dynamic_weight_quant
        dynamic_supported = (
            quant_algo in (QuantAlgo.FP8, QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.NVFP4)
            and dynamic_weights
        )
        static_supported = quant_algo in (QuantAlgo.NVFP4, QuantAlgo.FP8) and not dynamic_weights
        if quant_algo is not None and not (dynamic_supported or static_supported):
            raise NotImplementedError(
                "MiniMax-H3 supports BF16, dynamically quantized FP8 / FP8_BLOCK_SCALES / NVFP4 "
                "weights, or a pre-quantized NVFP4 / FP8 checkpoint only."
            )
        # The dynamic loader does not initialize NVFP4's static activation scale.
        if (
            quant_algo == QuantAlgo.NVFP4
            and dynamic_weights
            and not model_config.force_dynamic_quantization
        ):
            raise NotImplementedError(
                f"MiniMax-H3 {quant_algo.name} requires force_dynamic_quantization=True; "
                "the dynamic loader does not calibrate Linear.input_scale, so the "
                "static activation-scale path would read an uninitialized scale."
            )

        # The packed sequence is long enough to fuse gate/up and SwiGLU.
        fuse_bf16_gate_up_swiglu = quant_algo is None

        cfg = model_config.pretrained_config
        num_attention_heads = cfg.num_attention_heads
        attention_head_dim = cfg.attention_head_dim
        hidden_size = cfg.hidden_size
        num_layers = cfg.num_layers
        num_refiner_layers = cfg.num_refiner_layers
        ffn_dim = cfg.ffn_dim
        in_channels = cfg.in_channels
        audio_in_channels = cfg.audio_in_channels
        patch_size = tuple(cfg.patch_size)
        text_dim = cfg.text_dim
        freq_dim = cfg.freq_dim
        time_embed_hidden_dim = cfg.time_embed_hidden_dim
        time_embed_dim = cfg.time_embed_dim
        rope_freq_dim = cfg.rope_freq_dim
        rope_theta = float(cfg.rope_theta)
        norm_eps = float(cfg.norm_eps)
        qk_norm_eps = float(cfg.qk_norm_eps)
        final_norm_eps = float(cfg.final_norm_eps)
        if model_config.parallel.token_sharded_tp != (token_tp is not None):
            raise ValueError("H3 token-sharded TP requires a pipeline-owned transport.")
        self._token_tp = token_tp
        self.sharder = H3SequenceSharder(
            model_config.visual_gen_mapping,
            num_attention_heads=num_attention_heads,
            token_tp=self._token_tp,
        )

        video_patch_dim = in_channels * patch_size[0] * patch_size[1] * patch_size[2]
        # Block-scaled GEMMs require aligned dimensions. Keep the checkpoint's
        # small FP32 media projections unquantized, including their output heads.
        if quant_algo == QuantAlgo.FP8_BLOCK_SCALES:
            excluded = list(model_config.quant_config.exclude_modules or [])
            for name, input_dim, output_dim in (
                ("proj_in", video_patch_dim, hidden_size),
                ("audio_proj_in", audio_in_channels, hidden_size),
                ("proj_out", hidden_size, video_patch_dim),
                ("audio_proj_out", hidden_size, audio_in_channels),
            ):
                if input_dim % 128 or output_dim % 128:
                    if name not in excluded:
                        excluded.append(name)
            model_config.quant_config.exclude_modules = excluded
        self.config = SimpleNamespace(
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_refiner_layers=num_refiner_layers,
            ffn_dim=ffn_dim,
            in_channels=in_channels,
            audio_in_channels=audio_in_channels,
            patch_size=patch_size,
            text_dim=text_dim,
            freq_dim=freq_dim,
            time_embed_hidden_dim=time_embed_hidden_dim,
            time_embed_dim=time_embed_dim,
            rope_freq_dim=rope_freq_dim,
            rope_theta=rope_theta,
            norm_eps=norm_eps,
            qk_norm_eps=qk_norm_eps,
            final_norm_eps=final_norm_eps,
        )

        fp32_linear_kwargs = {
            "dtype": torch.float32,
            "mapping": model_config.mapping,
            "quant_config": model_config.quant_config,
            "skip_create_weights_in_init": model_config.skip_create_weights_in_init,
            "force_dynamic_quantization": model_config.force_dynamic_quantization,
            "tensor_parallel_mode": None,
            "reduce_output": False,
        }
        bf16_linear_kwargs = {
            "dtype": model_config.torch_dtype,
            "mapping": model_config.mapping,
            "quant_config": model_config.quant_config,
            "skip_create_weights_in_init": model_config.skip_create_weights_in_init,
            "force_dynamic_quantization": model_config.force_dynamic_quantization,
            "tensor_parallel_mode": None,
            "reduce_output": False,
        }

        self.proj_in = Linear(video_patch_dim, hidden_size, bias=True, **fp32_linear_kwargs)
        self.audio_proj_in = Linear(audio_in_channels, hidden_size, bias=True, **fp32_linear_kwargs)
        self.context_embedder = Linear(text_dim, hidden_size, bias=True, **bf16_linear_kwargs)

        self.time_proj = Timesteps(
            num_channels=freq_dim,
            flip_sin_to_cos=True,
            downscale_freq_shift=0,
        )
        self.time_embedder = TimestepEmbedding(
            in_channels=freq_dim,
            time_embed_dim=time_embed_hidden_dim,
            out_dim=time_embed_dim,
        )
        self.rope = MiniMaxH3RotaryPosEmbed(rope_freq_dim, rope_theta)

        self.attention_runtime = (
            attention_runtime if attention_runtime is not None else H3AttentionRuntime()
        )
        self.token_refiner = MiniMaxH3TokenRefiner(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            ffn_dim=ffn_dim,
            num_layers=num_refiner_layers,
            norm_eps=norm_eps,
            qk_norm_eps=qk_norm_eps,
            final_norm_eps=final_norm_eps,
            model_config=model_config,
            fuse_bf16_gate_up_swiglu=fuse_bf16_gate_up_swiglu,
            attention_runtime=self.attention_runtime,
            token_tp=self._token_tp,
        )
        self.transformer_blocks = nn.ModuleList(
            [
                MiniMaxH3TransformerBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    ffn_dim=ffn_dim,
                    time_embed_dim=time_embed_dim,
                    attention_cls=attention_cls,
                    norm_eps=norm_eps,
                    qk_norm_eps=qk_norm_eps,
                    model_config=model_config,
                    layer_idx=layer_idx,
                    fuse_bf16_gate_up_swiglu=fuse_bf16_gate_up_swiglu,
                    attention_runtime=self.attention_runtime,
                )
                for layer_idx in range(num_layers)
            ]
        )
        self.norm_out = MiniMaxH3AdaLayerNormOut(
            hidden_size,
            time_embed_dim,
            final_norm_eps,
            model_config,
        )
        self.proj_out = Linear(hidden_size, video_patch_dim, bias=True, **fp32_linear_kwargs)
        self.audio_proj_out = Linear(
            hidden_size, audio_in_channels, bias=True, **fp32_linear_kwargs
        )

        self.apply_quant_config_exclude_modules()
        if self._token_tp is not None:
            for root in (self.token_refiner.refiner_blocks, self.transformer_blocks):
                for module in root.modules():
                    if isinstance(module, Linear) and module.tp_mode in ("column", "row"):
                        module.set_token_tp(self._token_tp)

    def cleanup(self) -> None:
        """Release attention workspaces, plan caches, cuDNN graphs, and CUDA streams."""
        self.attention_runtime.cleanup()

    def register_cuda_graph_extra_key_fns(self, runner: Any) -> None:
        """Key VC-Attention and ``ignore_steps`` CUDA graphs from explicit ``step_context``."""
        super().register_cuda_graph_extra_key_fns(runner)
        quant_config = self.model_config.attention.quant_attention_config
        if quant_config is not None and quant_config.ignore_steps:
            runner.register_extra_key_fn(
                "attention_quant_ignored",
                lambda *args, **kwargs: (
                    step_ctx.attention_quant_ignored
                    if isinstance(step_ctx := kwargs.get("step_context"), H3StepContext)
                    else False
                ),
            )
        if isinstance(quant_config, VCQuantAttentionConfig) and not quant_config.repair_budget:
            runner.register_extra_key_fn(
                "vc_smooth_phase",
                lambda *args, **kwargs: (
                    vc_smooth_phase(step_ctx.denoise_step)
                    if isinstance(step_ctx := kwargs.get("step_context"), H3StepContext)
                    else None
                ),
            )

    # Family Linears that fuse several checkpoint Linears, and the checkpoint names the
    # fused module stands for, relative to the parent module.
    _FUSED_CHECKPOINT_LINEARS = {
        "qkv_proj": ("to_q", "to_k", "to_v"),
        "gate_up_proj": ("net.0.proj",),
        "down_proj": ("net.2",),
    }

    @classmethod
    def _checkpoint_linear_names(cls, name: str) -> tuple[str, ...]:
        """Checkpoint module names behind Linear ``name`` (one, or several when fused)."""
        parent, _, leaf = name.rpartition(".")
        members = cls._FUSED_CHECKPOINT_LINEARS.get(leaf)
        if members is None:
            return (name,)
        return tuple(f"{parent}.{member}" if parent else member for member in members)

    def apply_quant_config_exclude_modules(self) -> None:
        """Keep the Linears the quant_config excludes in high precision, before weights load.

        Exclusion lists use checkpoint names (``attn.to_q``, ``ff.net.0.proj``), so a fused
        Linear is excluded when all of its checkpoint members are; excluding only part of one
        is an error.
        """
        quant_config = self.model_config.quant_config
        if quant_config is None or quant_config.exclude_modules is None:
            return

        is_excluded = quant_config.is_module_excluded_from_quantization
        for name, module in self.named_modules():
            if not isinstance(module, Linear) or not module.has_any_quant:
                continue
            members = self._checkpoint_linear_names(name)
            excluded = [is_excluded(member) for member in members]
            if is_excluded(name) or all(excluded):
                module.disable_quantization()
            elif any(excluded):
                raise ValueError(
                    f"exclude_modules covers only part of the fused Linear '{name}': "
                    + ", ".join(
                        f"{member} {'excluded' if e else 'quantized'}"
                        for member, e in zip(members, excluded)
                    )
                )

    def _project(self, projection: Linear, x: torch.Tensor) -> torch.Tensor:
        # The NVFP4 quantizer consumes BF16 media activations; other projections run in FP32.
        dtype = self.model_config.torch_dtype if projection.has_nvfp4 else torch.float32
        return projection(x.to(dtype))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def prepare_static_context(
        self,
        encoder_hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        step_context: H3StepContext | None = None,
    ) -> MiniMaxH3StaticContext:
        """Project/refine text and build RoPE once for an entire request."""

        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.dtype))
        text_embeds = self.token_refiner(text_embeds, step_context=step_context)
        return MiniMaxH3StaticContext(
            text_embeds=text_embeds,
            rotary_emb=self.rope(position_ids),
        )

    def attach_layout_info(
        self,
        static_context: MiniMaxH3StaticContext,
        *,
        token_tags: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        cpu_token_tags: Optional[torch.Tensor] = None,
        cpu_video_indices: Optional[torch.Tensor] = None,
        cpu_audio_indices: Optional[torch.Tensor] = None,
        cpu_text_indices: Optional[torch.Tensor] = None,
        num_condition_video_rows: int = 0,
        timestep_plan: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        cpu_timestep_plan: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> MiniMaxH3LayoutInfo:
        """Validate request-static layout tensors once on CPU and cache layout metadata."""
        sequence_length = static_context.sequence_length
        tags_cpu = token_tags.detach().cpu() if cpu_token_tags is None else cpu_token_tags
        if tags_cpu.shape != (sequence_length,):
            raise ValueError(
                "token_tags and timestep_indices must match the packed sequence length."
            )
        has_existing_padding = False
        valid_seq_len_if_padded = None
        has_interior_padding = False
        if tags_cpu.numel():
            tag_min = int(tags_cpu.min().item())
            tag_max = int(tags_cpu.max().item())
            if tag_min < -1 or tag_max >= MINIMAX_H3_MODALITY_NUM:
                raise ValueError("token_tags values must be one of -1, 0, 1, or 2.")
            has_existing_padding = tag_min < 0
            if has_existing_padding:
                valid_seq_len_if_padded = int((tags_cpu >= 0).sum().item())
                if sequence_length > 1:
                    has_interior_padding = bool(((tags_cpu[:-1] < 0) & (tags_cpu[1:] >= 0)).any())

        vid_cpu = video_indices.detach().cpu() if cpu_video_indices is None else cpu_video_indices
        aud_cpu = audio_indices.detach().cpu() if cpu_audio_indices is None else cpu_audio_indices
        txt_cpu = text_indices.detach().cpu() if cpu_text_indices is None else cpu_text_indices
        pack_kind, n_text, n_audio, n_video, n_cond_video = _detect_contiguous_pack_layout(
            sequence_length,
            has_existing_padding,
            vid_cpu,
            aud_cpu,
            txt_cpu,
            num_condition_video_rows=num_condition_video_rows,
        )

        token_tags_nonneg = token_tags if not has_existing_padding else token_tags.clamp(min=0)
        validated_timesteps: dict[
            tuple[int, int], tuple[torch.Tensor, torch.Tensor, int | None, int | None]
        ] = {}
        adaln_indices_i32: dict[tuple[int, int], torch.Tensor] = {}
        if timestep_plan is not None:
            cpu_pairs = cpu_timestep_plan if cpu_timestep_plan is not None else timestep_plan
            # Steps may share one index tensor; scan each distinct tensor once.
            index_bounds: dict[int, tuple[int, int]] = {}
            for (unique_ts, ts_idx), (cpu_unique_ts, cpu_ts_idx) in zip(
                timestep_plan, cpu_pairs, strict=True
            ):
                if ts_idx.shape != (sequence_length,):
                    raise ValueError(
                        "token_tags and timestep_indices must match the packed sequence length."
                    )
                if cpu_ts_idx.numel():
                    bounds = index_bounds.get(id(cpu_ts_idx))
                    if bounds is None:
                        bounds = (int(cpu_ts_idx.min().item()), int(cpu_ts_idx.max().item()))
                        index_bounds[id(cpu_ts_idx)] = bounds
                    idx_min, idx_max = bounds
                    if idx_min < 0 or idx_max >= cpu_unique_ts.shape[0]:
                        raise ValueError(
                            "timestep_indices contains an index outside the timestep table."
                        )
                key = (id(ts_idx), id(unique_ts))
                validated_timesteps[key] = (
                    ts_idx,
                    unique_ts,
                    _tensor_version(ts_idx),
                    _tensor_version(unique_ts),
                )
                if ts_idx.device == token_tags_nonneg.device:
                    adaln_indices_i32[key] = (
                        (ts_idx * MINIMAX_H3_MODALITY_NUM + token_tags_nonneg)
                        .to(torch.int32)
                        .contiguous()
                    )

        layout_info = MiniMaxH3LayoutInfo(
            sequence_length=sequence_length,
            token_tags=token_tags,
            token_tags_version=_tensor_version(token_tags),
            token_tags_nonneg=token_tags_nonneg,
            video_indices=video_indices,
            video_indices_version=_tensor_version(video_indices),
            audio_indices=audio_indices,
            audio_indices_version=_tensor_version(audio_indices),
            text_indices=text_indices,
            text_indices_version=_tensor_version(text_indices),
            has_existing_padding=has_existing_padding,
            valid_seq_len_if_padded=valid_seq_len_if_padded,
            has_interior_padding=has_interior_padding,
            pack_kind=pack_kind,
            n_text=n_text,
            n_audio=n_audio,
            n_video=n_video,
            n_cond_video=n_cond_video,
            validated_timesteps=validated_timesteps,
            adaln_indices_i32=adaln_indices_i32,
        )
        static_context.layout_info = layout_info
        return layout_info

    def prepare_adaln_plan(
        self,
        unique_timesteps_per_step: list[torch.Tensor],
    ) -> Optional[list[MiniMaxH3StepAdaLN]]:
        """Batch cross-step ``adaln_proj`` and ``norm_out`` projections once per request.

        Because each step's modulation depends only on the deterministic schedule in
        ``row_timestep_plan``, running one batched GEMM per block over all unique
        step timesteps reads the ~26 GB of AdaLN weights once instead of once per
        denoising step. Quantized linear layers fall back to per-step projection so
        per-step dynamic quantization scales are unchanged.
        """
        if not unique_timesteps_per_step or not self.transformer_blocks:
            return None
        raw_blocks = [getattr(block, "_orig_mod", block) for block in self.transformer_blocks]
        raw_norm_out = getattr(self.norm_out, "_orig_mod", self.norm_out)
        if not all(
            hasattr(block, "adaln_proj") and hasattr(block.adaln_proj, "linear")
            for block in raw_blocks
        ):
            return None
        if (
            any(block.adaln_proj.linear.has_any_quant for block in raw_blocks)
            or raw_norm_out.linear.has_any_quant
        ):
            return None
        counts = [int(ts.shape[0]) for ts in unique_timesteps_per_step]
        total_t = sum(counts)
        if total_t == 0:
            return None

        mod_cols = 6 * self.config.hidden_size
        # Bound cross-step modulation plan memory (50 blocks * 97 rows * 3 * 6 * 5376 BF16 ~= 895 MiB).
        estimated_bytes = len(raw_blocks) * total_t * MINIMAX_H3_MODALITY_NUM * mod_cols * 2
        if estimated_bytes > 1024 * 1024 * 1024:
            return None

        try:
            per_step_temb = [
                self.time_embedder(self.time_proj(ts).to(self.time_embedder.linear_1.weight.dtype))
                for ts in unique_timesteps_per_step
            ]
            all_temb = torch.cat(per_step_temb, dim=0)
            all_silu_fp32 = F.silu(all_temb)
            silu_by_dtype: dict[torch.dtype, torch.Tensor] = {}

            def _silu_for(dtype: torch.dtype) -> torch.Tensor:
                cached = silu_by_dtype.get(dtype)
                if cached is None:
                    cached = all_silu_fp32.to(dtype)
                    silu_by_dtype[dtype] = cached
                return cached

            num_steps = len(counts)
            step_block_mods: list[list[torch.Tensor]] = [[] for _ in range(num_steps)]
            for raw_block in raw_blocks:
                all_mod = raw_block.adaln_proj.linear(_silu_for(raw_block.adaln_proj.linear.dtype))
                offset = 0
                for step_idx, n_t in enumerate(counts):
                    step_block_mods[step_idx].append(
                        all_mod[offset : offset + n_t].view(n_t * MINIMAX_H3_MODALITY_NUM, mod_cols)
                    )
                    offset += n_t

            norm_out_silu = _silu_for(raw_norm_out.linear.dtype)
            plan: list[MiniMaxH3StepAdaLN] = []
            offset = 0
            for step_idx, (temb, n_t) in enumerate(zip(per_step_temb, counts, strict=True)):
                nmod = raw_norm_out.linear(norm_out_silu[offset : offset + n_t])
                offset += n_t
                plan.append(
                    MiniMaxH3StepAdaLN(
                        temb=temb,
                        block_mods=tuple(step_block_mods[step_idx]),
                        norm_out_mod=nmod,
                    )
                )
            return plan
        except torch.cuda.OutOfMemoryError:
            return None

    def _validate_layout(
        self,
        sequence_length: int,
        token_tags: torch.Tensor,
        timestep_indices: torch.Tensor,
        timestep: torch.Tensor,
        *,
        skip_token_tags: bool = False,
        skip_timestep_indices: bool = False,
    ) -> None:
        """Range-check the packed layout; the fused AdaLN kernels gather ``mod[idx]`` without bounds checks."""
        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
            raise ValueError(
                "token_tags and timestep_indices must match the packed sequence length."
            )
        if (
            not skip_token_tags
            and token_tags.numel()
            and (token_tags.min().item() < -1 or token_tags.max().item() >= MINIMAX_H3_MODALITY_NUM)
        ):
            raise ValueError("token_tags values must be one of -1, 0, 1, or 2.")
        if (
            not skip_timestep_indices
            and timestep_indices.numel()
            and (
                timestep_indices.min().item() < 0
                or timestep_indices.max().item() >= timestep.shape[0]
            )
        ):
            raise ValueError("timestep_indices contains an index outside the timestep table.")

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
        timestep: torch.Tensor,
        conditioning_timesteps: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_kwargs: Optional[dict[str, object]] = None,
        return_dict: bool = True,
        static_context: Optional[MiniMaxH3StaticContext] = None,
        vsa_metadata: H3VSAMetadata | None = None,
        precomputed_adaln: Optional[MiniMaxH3StepAdaLN] = None,
        stack_cache: Callable[[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]], torch.Tensor]
        | None = None,
        *,
        step_context: H3StepContext | None = None,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
        """Predict packed velocities using native conditioning and normalized attention time.

        ``conditioning_timesteps`` is the unique H3 time table for AdaLN;
        ``timestep`` is descending noise in [0, 1] for attention/graph scheduling.
        ``stack_cache`` takes the local padded ``[batch, sequence, hidden]`` rows
        and the callable for the block stack before final normalization. It
        returns rows of the same shape and dtype. The stack callable preserves
        its input so SeaCache can compute the residual against it.
        """
        del attention_kwargs
        if position_ids is None:
            if static_context is None:
                raise ValueError("position_ids is required when static_context is not provided.")
            sequence_length = static_context.sequence_length
        else:
            if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
                raise ValueError(
                    f"position_ids must have shape [sequence_length, 3], got {list(position_ids.shape)}."
                )
            sequence_length = position_ids.shape[0]
        layout_info: Optional[MiniMaxH3LayoutInfo] = None
        if static_context is not None and static_context.layout_info is not None:
            candidate_info = static_context.layout_info
            if candidate_info.matches_layout(
                sequence_length, token_tags, video_indices, audio_indices, text_indices
            ):
                layout_info = candidate_info

        skip_tags = layout_info is not None
        skip_ts = layout_info is not None and layout_info.has_validated_timesteps(
            timestep_indices, conditioning_timesteps
        )
        self._validate_layout(
            sequence_length,
            token_tags,
            timestep_indices,
            conditioning_timesteps,
            skip_token_tags=skip_tags,
            skip_timestep_indices=skip_ts,
        )

        if static_context is None:
            if encoder_hidden_states is None or position_ids is None:
                raise ValueError(
                    "encoder_hidden_states and position_ids are required to prepare static context."
                )
            refiner_step_context = (
                H3StepContext(attention_quant_ignored=True)
                if step_context is not None and step_context.attention_quant_ignored
                else None
            )
            static_context = self.prepare_static_context(
                encoder_hidden_states,
                position_ids,
                step_context=refiner_step_context,
            )

        if static_context.sequence_length != sequence_length:
            raise ValueError("static_context RoPE length must match the packed sequence length.")

        self.sharder.begin(hidden_states.shape[0], sequence_length)

        if static_context.text_embeds.shape[1] != text_indices.numel():
            raise ValueError("text_indices must contain one entry for every cached text embedding.")

        text_embeds = static_context.text_embeds
        # A sharded rank embeds and unembeds only the rows it owns (rank_local_projections.py).
        # Each half runs the full-sequence statements when its conditions do not hold.
        rank_local = self.sharder.size > 1
        local_rows = (
            embed_local_rows(self, hidden_states, audio_hidden_states, text_embeds, layout_info)
            if rank_local
            else None
        )
        hidden_states_are_local = local_rows is not None
        if not hidden_states_are_local:
            video_embeds = self._project(self.proj_in, hidden_states)
            audio_embeds = self._project(self.audio_proj_in, audio_hidden_states)
        if hidden_states_are_local:
            packed_hidden_states = local_rows
        # Reached only when the rows are not local, so video_embeds and audio_embeds are bound
        # from here on; the type checker cannot follow that across the two tests of the flag.
        elif (
            layout_info is not None
            and layout_info.pack_kind == "t2va"
            and video_embeds.shape[1] == layout_info.n_video  # pyrefly: ignore [unbound-name]
            and audio_embeds.shape[1] == layout_info.n_audio  # pyrefly: ignore [unbound-name]
        ):
            packed_hidden_states = torch.cat(
                (
                    text_embeds,
                    audio_embeds.to(text_embeds.dtype),
                    video_embeds.to(text_embeds.dtype),
                ),
                dim=1,
            )
        elif (
            layout_info is not None
            and layout_info.pack_kind == "fl2va"
            and video_embeds.shape[1] == layout_info.n_video
            and audio_embeds.shape[1] == layout_info.n_audio
        ):
            video_bf16 = video_embeds.to(text_embeds.dtype)
            c = layout_info.n_cond_video
            packed_hidden_states = torch.cat(
                (
                    text_embeds,
                    video_bf16[:, :c],
                    audio_embeds.to(text_embeds.dtype),
                    video_bf16[:, c:],
                ),
                dim=1,
            )
        else:
            packed_hidden_states = text_embeds.new_zeros(
                (text_embeds.shape[0], sequence_length, text_embeds.shape[-1])
            )
            if not (
                packed_hidden_states.requires_grad
                or text_embeds.requires_grad
                or video_embeds.requires_grad
                or audio_embeds.requires_grad
            ):
                packed_hidden_states.index_copy_(1, text_indices, text_embeds)
                packed_hidden_states.index_copy_(
                    1, video_indices, video_embeds.to(text_embeds.dtype)
                )
                packed_hidden_states.index_copy_(
                    1, audio_indices, audio_embeds.to(text_embeds.dtype)
                )
            else:
                packed_hidden_states = packed_hidden_states.index_copy(1, text_indices, text_embeds)
                packed_hidden_states = packed_hidden_states.index_copy(
                    1, video_indices, video_embeds.to(text_embeds.dtype)
                )
                packed_hidden_states = packed_hidden_states.index_copy(
                    1, audio_indices, audio_embeds.to(text_embeds.dtype)
                )

        if precomputed_adaln is not None:
            temb = precomputed_adaln.temb
        else:
            temb = self.time_proj(conditioning_timesteps)
            temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
        cached_adaln_i32 = (
            layout_info.get_adaln_indices_i32(timestep_indices, conditioning_timesteps)
            if layout_info is not None
            else None
        )
        if cached_adaln_i32 is not None:
            adaln_indices = cached_adaln_i32
        else:
            token_tags_nonneg = (
                layout_info.token_tags_nonneg
                if layout_info is not None
                else token_tags.clamp(min=0)
            )
            adaln_indices = (timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags_nonneg).to(
                torch.int32
            )
        rotary_emb = static_context.rotary_emb
        (
            packed_hidden_states,
            adaln_indices,
            timestep_indices_for_norm,
            rotary_emb,
            key_padding_mask,
            valid_seq_len,
            padded_token_tags,
        ) = shard_dit_inputs(
            packed_hidden_states,
            adaln_indices,
            timestep_indices,
            token_tags,
            rotary_emb,
            self.sharder,
            self._padding_delivery,
            self._requires_trailing_padding,
            has_existing_padding=(
                layout_info.has_existing_padding if layout_info is not None else None
            ),
            valid_seq_len_if_padded=(
                layout_info.valid_seq_len_if_padded if layout_info is not None else None
            ),
            has_interior_padding=(
                layout_info.has_interior_padding if layout_info is not None else None
            ),
            hidden_states_are_local=hidden_states_are_local,
        )

        attention_inputs: dict[str, Any] = (
            {} if vsa_metadata is None else {"vsa_metadata": vsa_metadata}
        )
        if self._takes_token_tags:
            attention_inputs["token_tags"] = padded_token_tags
        if self._takes_step_context and step_context is not None:
            attention_inputs["step_context"] = step_context

        computed_output: torch.Tensor | None = None
        norm_out_mod = precomputed_adaln.norm_out_mod if precomputed_adaln is not None else None

        def run_stack(stack_rows: torch.Tensor) -> torch.Tensor:
            nonlocal computed_output
            can_defer = (
                stack_rows.dtype == torch.bfloat16
                and stack_rows.is_cuda
                and len(self.transformer_blocks) >= 2
                and all(_supports_xblk_adaln(block) for block in self.transformer_blocks)
            )
            pending_ff: Optional[torch.Tensor] = None
            pending_gate: Optional[torch.Tensor] = None
            block_mods: tuple[Optional[torch.Tensor], ...] = (
                precomputed_adaln.block_mods
                if precomputed_adaln is not None
                else (None,) * len(self.transformer_blocks)
            )
            for block, block_mod in zip(self.transformer_blocks, block_mods, strict=True):
                block_kwargs = dict(valid_seq_len=valid_seq_len, **attention_inputs)
                if block_mod is not None:
                    block_kwargs["precomputed_mod"] = block_mod
                if can_defer:
                    stack_rows, pending_ff, pending_gate = block(
                        stack_rows,
                        temb,
                        adaln_indices,
                        rotary_emb,
                        key_padding_mask,
                        timestep,
                        prev_ff_output=pending_ff,
                        prev_gate_mlp=pending_gate,
                        defer_mlp_residual=True,
                        **block_kwargs,
                    )
                else:
                    stack_rows = block(
                        stack_rows,
                        temb,
                        adaln_indices,
                        rotary_emb,
                        key_padding_mask,
                        timestep,
                        **block_kwargs,
                    )

            if pending_ff is not None:
                output = self.norm_out(
                    stack_rows,
                    temb,
                    timestep_indices_for_norm,
                    precomputed_mod=norm_out_mod,
                    prev_residual_add=(pending_ff, pending_gate, adaln_indices),
                )
            else:
                output = self.norm_out(
                    stack_rows,
                    temb,
                    timestep_indices_for_norm,
                    precomputed_mod=norm_out_mod,
                )
            if stack_cache is None:
                return output
            # Keep the fused result on computed steps. Cache the rows before normalization.
            computed_output = output
            if pending_ff is not None:
                assert pending_gate is not None
                return torch.addcmul(
                    stack_rows, pending_gate.index_select(0, adaln_indices), pending_ff
                )
            return stack_rows

        if stack_cache is None:
            # Transfer ownership so the caller does not retain the packed input
            # (or its full backing storage on a shard) beyond the first block.
            stack_input = [packed_hidden_states]
            del packed_hidden_states
            packed_hidden_states = run_stack(stack_input.pop())
        else:
            packed_hidden_states = stack_cache(packed_hidden_states, run_stack)
            if computed_output is not None:
                packed_hidden_states = computed_output
                del computed_output
            else:
                packed_hidden_states = self.norm_out(
                    packed_hidden_states,
                    temb,
                    timestep_indices_for_norm,
                    precomputed_mod=norm_out_mod,
                )
        unembed_local = rank_local and can_unembed_local_rows(self)
        if not unembed_local:
            packed_hidden_states = self.sharder.gather(
                packed_hidden_states,
                dim=1,
                unpad_to=sequence_length,
            )
        if unembed_local:
            video_output, audio_output = unembed_local_rows(
                self,
                packed_hidden_states,
                layout_info,
                sequence_length,
                video_indices,
                audio_indices,
            )
        elif not self.proj_out.has_any_quant and not self.audio_proj_out.has_any_quant:
            if layout_info is not None and layout_info.pack_kind == "t2va":
                a_start = layout_info.n_text
                v_start = a_start + layout_info.n_audio
                video_hidden = packed_hidden_states[:, v_start:]
                audio_hidden = packed_hidden_states[:, a_start:v_start]
            elif layout_info is not None and layout_info.pack_kind == "fl2va":
                t_end = layout_info.n_text
                a_start = t_end + layout_info.n_cond_video
                a_end = a_start + layout_info.n_audio
                video_hidden = torch.cat(
                    (packed_hidden_states[:, t_end:a_start], packed_hidden_states[:, a_end:]),
                    dim=1,
                )
                audio_hidden = packed_hidden_states[:, a_start:a_end]
            else:
                video_hidden = packed_hidden_states.index_select(1, video_indices)
                audio_hidden = packed_hidden_states.index_select(1, audio_indices)
            video_output = self._project(self.proj_out, video_hidden)
            audio_output = self._project(self.audio_proj_out, audio_hidden)
        else:
            video_output = self._project(self.proj_out, packed_hidden_states).index_select(
                1, video_indices
            )
            audio_output = self._project(self.audio_proj_out, packed_hidden_states).index_select(
                1, audio_indices
            )

        if not return_dict:
            return video_output, audio_output
        return MiniMaxH3TransformerOutput(
            sample=video_output,
            audio_sample=audio_output,
        )

    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        load_transformer_weights(self, weights)

    def post_load_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, Linear):
                module.post_load_weights()
        # The released BF16 checkpoint deliberately keeps these modules in FP32.
        for module in (
            self.proj_in,
            self.audio_proj_in,
            self.proj_out,
            self.audio_proj_out,
        ):
            if not module.has_any_quant:
                module.to(torch.float32)
        self.time_embedder.to(torch.float32)
