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

import os
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Hashable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from torch.nn.attention import SDPBackend, sdpa_kernel

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import AttentionConfig

from .....catalog.attention import KeyPadding
from ...components.attention import MiniMaxH3RotaryPosEmbed
from ...components.attention_adapters import padding_delivery
from ...components.mlp import GatedMLP
from ...components.norm import RMSNorm
from ...components.transformer import (
    MiniMaxH3Transformer3DModel as _StockMiniMaxH3Transformer3DModel,
)
from ...ops.vsa import H3VSAMetadata
from ...weights import load_transformer_weights, map_runtime_lora_names
from ..ops.adaln import gate_res_norm_mod as h3_gate_res_norm_mod
from ..ops.adaln import gate_res_norm_mod_ext as h3_gate_res_norm_mod_ext
from ..ops.adaln import gate_res_norm_mod_final as h3_gate_res_norm_mod_final
from ..ops.adaln import gate_res_norm_mod_final_fp32 as h3_gate_res_norm_mod_final_fp32
from ..ops.adaln import h3_adaln_supported, step_boundary_fp32_pack_enabled
from ..ops.adaln import norm_mod as h3_norm_mod
from ..ops.adaln import norm_mod_fp32_in as h3_norm_mod_fp32_in
from ..ops.adaln import norm_mod_pack_fp32 as h3_norm_mod_pack_fp32
from ..ops.linear import register_h3_tunable_tactics
from ..ops.ulysses_qkv import get_active_ulysses_token_shard
from .adaln_plan_cache import get_adaln_plan_cache, invalidate_adaln_plan_cache
from .attention import MiniMaxH3Attention, _dense_attention_model_config
from .dense_attention import _small_dense_sdpa, key_padding, warm_small_dense_sdpa
from .linear import Linear
from .sequence_sharder import (
    H3SequenceSharder,
    H3ShardedStepPlan,
    build_sharded_step_plan,
    shard_dit_inputs,
    shard_refiner_inputs,
)

MINIMAX_H3_MODALITY_NUM = 3


def takes_key_padding_mask(attention_config: AttentionConfig) -> bool:
    return key_padding(attention_config) is not KeyPadding.NONE


def _supports_valid_seq_len_trimming(attention_config: AttentionConfig) -> bool:
    backend = str(getattr(attention_config, "backend", "VANILLA") or "VANILLA").upper()
    if backend == "TRTLLM":
        return True
    if backend not in ("VANILLA", "FLASHINFER"):
        return False
    if getattr(attention_config, "quant_attention_config", None) is not None:
        return False
    sparse_cfg = getattr(attention_config, "sparse_attention_config", None)
    if sparse_cfg is not None:
        return False
    return True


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


@dataclass(frozen=True)
class MiniMaxH3StepAdaLN:
    """Immutable precomputed AdaLN modulation tables for one denoising step."""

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
        self._fused_adaln = h3_adaln_supported(hidden_size, model_config.torch_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        timestep_indices: torch.Tensor,
        precomputed_mod: Optional[torch.Tensor] = None,
        *,
        prev_residual_add: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        mod_out = (
            precomputed_mod
            if precomputed_mod is not None
            else self.linear(F.silu(temb).to(self.linear.dtype))
        )
        if prev_residual_add is not None:
            prev_ff, prev_gate, adaln_indices = prev_residual_add
            if (
                self._fused_adaln
                and hidden_states.numel() > 0
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.is_cuda
                and self.norm.weight is not None
                and self.norm.weight.dtype == torch.bfloat16
                and mod_out.dtype == torch.bfloat16
                and mod_out.ndim == 2
                and mod_out.shape[1] == 2 * hidden_states.shape[-1]
            ):
                idx = (
                    timestep_indices
                    if timestep_indices.is_contiguous()
                    else timestep_indices.contiguous()
                )
                gate_idx = (
                    adaln_indices if adaln_indices.is_contiguous() else adaln_indices.contiguous()
                )
                final_fn = (
                    h3_gate_res_norm_mod_final_fp32
                    if out_dtype == torch.float32
                    else h3_gate_res_norm_mod_final
                )
                return final_fn(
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
        elif (
            self._fused_adaln
            and hidden_states.numel() > 0
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_cuda
            and self.norm.weight is not None
            and self.norm.weight.dtype == torch.bfloat16
            and mod_out.dtype == torch.bfloat16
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
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(
            hidden_size=hidden_size, eps=norm_eps, dtype=model_config.torch_dtype, has_weights=True
        )
        self.attn = MiniMaxH3Attention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            qk_norm_eps=qk_norm_eps,
            model_config=_dense_attention_model_config(model_config),
            layer_idx=layer_idx,
            module_name=f"token_refiner.refiner_blocks.{layer_idx}.attn",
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
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            _norm_2d(self.norm1, hidden_states),
            key_padding_mask=key_padding_mask,
            valid_seq_len=valid_seq_len,
        )
        residual = hidden_states
        hidden_states = _norm_2d(self.norm2, hidden_states)
        hidden_states = self.ff(hidden_states.reshape(-1, hidden_states.shape[-1])).reshape_as(
            hidden_states
        )
        return residual + hidden_states

    def forward_local_dense(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        q, k, v = self.attn._project_qkv(_norm_2d(self.norm1, hidden_states), None)
        num_heads = int(self.attn.local_num_attention_heads)
        head_dim = int(self.attn.head_dim)
        q_bh = q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        k_bh = k.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        v_bh = v.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        scale = float(getattr(self.attn, "scale", head_dim**-0.5))
        try:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                attn_out = F.scaled_dot_product_attention(
                    q_bh, k_bh, v_bh, is_causal=False, scale=scale
                )
            attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, num_heads * head_dim)
        except RuntimeError:
            try:
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                    attn_out = F.scaled_dot_product_attention(
                        q_bh, k_bh, v_bh, is_causal=False, scale=scale
                    )
                attn_out = attn_out.transpose(1, 2).reshape(
                    batch_size, seq_len, num_heads * head_dim
                )
            except RuntimeError:
                q_bshd = q.view(batch_size, seq_len, num_heads, head_dim)
                k_bshd = k.view(batch_size, seq_len, num_heads, head_dim)
                v_bshd = v.view(batch_size, seq_len, num_heads, head_dim)
                attn_out = _small_dense_sdpa(
                    q_bshd,
                    k_bshd,
                    v_bshd,
                    scale=scale,
                    key_padding_mask=None,
                    heads_first=False,
                )
                attn_out = attn_out.reshape(batch_size, seq_len, num_heads * head_dim)
        hidden_states = hidden_states + self.attn.to_out[0](attn_out)
        residual = hidden_states
        hidden_states = _norm_2d(self.norm2, hidden_states)
        hidden_states = self.ff(hidden_states.reshape(-1, hidden_states.shape[-1])).reshape_as(
            hidden_states
        )
        return residual + hidden_states


class MiniMaxH3TokenRefiner(nn.Module):
    _supports_valid_seq_len: bool | None = None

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
    ) -> None:
        super().__init__()
        self._attn_backend = model_config.attention.backend.upper()
        self._supports_key_padding_mask = takes_key_padding_mask(model_config.attention)
        self._supports_valid_seq_len = _supports_valid_seq_len_trimming(model_config.attention)
        self.sharder: H3SequenceSharder = H3SequenceSharder(
            model_config.visual_gen_mapping,
            num_attention_heads=num_attention_heads,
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

    def _can_use_local_dense(self, hidden_states: torch.Tensor) -> bool:
        try:
            max_seq = int(os.environ.get("TRTLLM_H3_LOCAL_REFINER_MAX_SEQ", "512"))
        except ValueError:
            max_seq = 512
        seq_len = int(hidden_states.shape[1])
        if max_seq <= 0 or seq_len <= 0 or seq_len > max_seq or not hidden_states.is_cuda:
            return False
        for block in self.refiner_blocks:
            blk = getattr(block, "_orig_mod", block)
            attn = getattr(blk, "attn", None)
            if attn is None or not hasattr(attn, "_project_qkv"):
                return False
            if int(getattr(attn, "tp_size", 1)) != 1:
                return False
            if bool(getattr(attn, "use_async_ulysses", False)):
                return False
            if int(getattr(attn, "local_num_attention_heads", 0)) != int(
                getattr(attn, "local_num_key_value_heads", -1)
            ):
                return False
            inner = getattr(attn, "attn", None)
            while inner is not None and hasattr(inner, "inner"):
                inner = getattr(inner, "inner", None)
            if (
                inner is None
                or getattr(inner, "recipe", None) is not None
                or bool(getattr(inner, "deco", False))
                or getattr(inner, "sol", None) is not None
            ):
                return False
        return True

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._can_use_local_dense(hidden_states):
            for block in self.refiner_blocks:
                hidden_states = block.forward_local_dense(hidden_states)
            return _norm_2d(self.final_norm, hidden_states)
        seq_len = hidden_states.shape[1]
        hidden_states, key_padding_mask, valid_seq_len = shard_refiner_inputs(
            hidden_states,
            self.sharder,
            self._attn_backend,
            self._supports_key_padding_mask,
            supports_valid_seq_len=self._supports_valid_seq_len,
        )
        for block in self.refiner_blocks:
            hidden_states = block(
                hidden_states,
                key_padding_mask=key_padding_mask,
                valid_seq_len=valid_seq_len,
            )
        hidden_states = _norm_2d(self.final_norm, hidden_states)
        return self.sharder.gather(hidden_states, dim=1, unpad_to=seq_len)


def trunk_attention_for(model_config: DiffusionModelConfig) -> type[MiniMaxH3Attention]:
    del model_config
    return MiniMaxH3Attention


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
        precomputed_norm1_hidden: Optional[torch.Tensor] = None,
        prev_ff_output: Optional[torch.Tensor] = None,
        prev_gate_mlp: Optional[torch.Tensor] = None,
        defer_mlp_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._fused_adaln and (
            hidden_states.dtype == torch.bfloat16
            or (hidden_states.dtype == torch.float32 and prev_ff_output is None)
        ):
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
                precomputed_mod=precomputed_mod,
                precomputed_norm1_hidden=precomputed_norm1_hidden,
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
        if precomputed_norm1_hidden is not None:
            norm_hidden_states = precomputed_norm1_hidden
        else:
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
        precomputed_mod: Optional[torch.Tensor] = None,
        precomputed_norm1_hidden: Optional[torch.Tensor] = None,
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
        elif precomputed_norm1_hidden is not None:
            norm_hidden_states = precomputed_norm1_hidden
        elif hidden_states.dtype == torch.float32:
            hidden_states, norm_hidden_states = h3_norm_mod_fp32_in(
                hidden_states,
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


_ADALN_UNIFIED_MOD_ROWS = (
    6  # matches adaln_cute.M_ROWS so Step 0 (3 rows) & Steps 1+ (6 rows) share 1 graph
)


def _env_block_caps_cache_enabled() -> bool:
    return os.environ.get("H3_BLOCK_CAPS_CACHE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _supports_xblk_adaln(block: nn.Module) -> bool:
    """True when ``block`` (eager or torch.compile-wrapped) supports cross-block AdaLN carry."""
    orig = getattr(block, "_orig_mod", block)
    return isinstance(orig, MiniMaxH3TransformerBlock) and bool(orig._fused_adaln)


def _supports_opaque_overlap_slot(block: nn.Module) -> bool:
    """True when ``block`` routes Ulysses-4 attention through the 0-guard slot-handoff overlap path."""
    orig = getattr(block, "_orig_mod", block)
    if not isinstance(orig, MiniMaxH3TransformerBlock):
        return False
    attn = getattr(orig, "attn", None)
    if (
        attn is None
        or getattr(attn, "use_async_ulysses", False)
        or not getattr(attn, "_ulysses_fused_qkv_p2p", False)
        or not getattr(attn, "fuse_qkv_qk_epilogue", False)
        or not getattr(attn, "fuse_qk_norm_rope", False)
    ):
        return False
    ulysses = getattr(attn, "attn", None)
    if (
        ulysses is None
        or not getattr(ulysses, "_out_overlap_enabled", False)
        or getattr(ulysses, "size", 0) != 4
        or not getattr(ulysses, "group_name", None)
        or not hasattr(ulysses, "resolve_split_qkv_overlap_slot")
    ):
        return False
    inner = getattr(ulysses, "inner", None)
    return (
        inner is not None
        and getattr(inner, "backend", None) == "FLASHINFER"
        and getattr(inner, "recipe", None) is None
    )


def _mark_dim_dynamic(tensor: torch.Tensor, dim: int) -> None:
    """Mark ``tensor`` dim symbolic for Dynamo on call #1 (idempotent, guards size >= 2)."""
    if tensor.ndim <= dim or tensor.shape[dim] < 2:
        return
    weak = getattr(tensor, "_dynamo_weak_dynamic_indices", None)
    if weak is not None and dim in weak:
        return
    strong = getattr(tensor, "_dynamo_dynamic_indices", None)
    if strong is not None and dim in strong:
        return
    mark_fn = getattr(torch._dynamo, "maybe_mark_dynamic", torch._dynamo.mark_dynamic)
    mark_fn(tensor, dim)


def _normalize_adaln_mod_rows(mod: torch.Tensor) -> torch.Tensor:
    """Extend Step-0 3-row modulation tables to 6 rows so Step 0 and Steps 1+ share one graph."""
    rows = mod.shape[0]
    if rows >= _ADALN_UNIFIED_MOD_ROWS:
        return mod
    pad_rows = _ADALN_UNIFIED_MOD_ROWS - rows
    if pad_rows <= rows:
        return torch.cat((mod, mod[:pad_rows]), dim=0)
    reps = (_ADALN_UNIFIED_MOD_ROWS + rows - 1) // rows
    return mod.repeat(reps, 1)[:_ADALN_UNIFIED_MOD_ROWS].contiguous()


class MiniMaxH3Transformer3DModel(_StockMiniMaxH3Transformer3DModel):
    """MiniMax-H3's packed single-stream joint audio-video transformer.

    Args:
        model_config: VisualGen configuration containing the checkpoint
            architecture, dtype, distributed mapping, and loading settings.
    """

    map_runtime_lora_names = staticmethod(map_runtime_lora_names)
    sharder: H3SequenceSharder
    _supports_valid_seq_len: bool | None = None

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        *,
        attention_cls: type[MiniMaxH3Attention] | None = None,
    ) -> None:
        BaseDiffusionModel.__init__(self, model_config)
        self._attn_backend = getattr(model_config.attention, "backend", "VANILLA")
        padding = key_padding(model_config.attention)
        self._padding_delivery = padding_delivery(model_config.attention)
        self._requires_trailing_padding = padding is KeyPadding.PREFIX
        self._supports_valid_seq_len = _supports_valid_seq_len_trimming(model_config.attention)
        self._uses_deco = False
        quant_algo = model_config.quant_config.quant_algo
        if quant_algo is not None and not (
            quant_algo in (QuantAlgo.FP8, QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.NVFP4)
            and model_config.dynamic_weight_quant
        ):
            raise NotImplementedError(
                "MiniMax-H3 supports BF16, or dynamically quantized FP8 / FP8_BLOCK_SCALES / NVFP4 weights only."
            )
        # The NVFP4 quantizer consumes BF16 media activations.
        self._projection_act_dtype = (
            model_config.torch_dtype if quant_algo == QuantAlgo.NVFP4 else torch.float32
        )
        # The dynamic loader does not initialize NVFP4's static activation scale.
        if quant_algo == QuantAlgo.NVFP4 and not model_config.force_dynamic_quantization:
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
        self.sharder: H3SequenceSharder = H3SequenceSharder(
            model_config.visual_gen_mapping,
            num_attention_heads=num_attention_heads,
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
        self._closed_loop_controller = None
        self._closed_loop_step_counter = 0
        self._closed_loop_need_begin_request = True

    def reset_closed_loop_step_counter(self) -> None:
        """Reset per-request step counter used by ``H3ClosedLoopController`` probe scheduling.

        Idempotent across multiple pre-loop context/plan preparation calls within one request;
        ``cl_ctrl.begin_request()`` is invoked exactly once on the first denoising ``forward()``.
        """
        cl_ctrl = self._closed_loop_controller
        if cl_ctrl is not None and hasattr(cl_ctrl, "flush_pending_window"):
            cl_ctrl.flush_pending_window()
        self._closed_loop_step_counter = 0
        self._closed_loop_need_begin_request = True

    def apply_quant_config_exclude_modules(self) -> None:
        quant_config = self.model_config.quant_config
        if quant_config is None or quant_config.exclude_modules is None:
            return

        for name, module in self.named_modules():
            if isinstance(module, Linear) and quant_config.is_module_excluded_from_quantization(
                name
            ):
                module.disable_quantization()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def prepare_refined_text_embeds(
        self,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Project and refine prompt embeddings asynchronously (layout-independent)."""
        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.dtype))
        return self.token_refiner(text_embeds)

    def prepare_static_context(
        self,
        encoder_hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        step_context: Any = None,
        pre_refined_text_embeds: Optional[torch.Tensor] = None,
    ) -> MiniMaxH3StaticContext:
        """Project/refine text and build RoPE once for an entire request."""
        del step_context
        self.reset_closed_loop_step_counter()
        if pre_refined_text_embeds is not None:
            text_embeds = pre_refined_text_embeds
        else:
            text_embeds = self.prepare_refined_text_embeds(encoder_hidden_states)
        return MiniMaxH3StaticContext(
            text_embeds=text_embeds,
            rotary_emb=self.rope(position_ids),
        )

    @torch.inference_mode()
    def warm_pre_denoise_gemms(
        self,
        *,
        proj_ms: tuple[int, ...] | None = None,
        audio_ms: tuple[int, ...] | None = None,
        dit_local_ms: tuple[int, ...] | None = None,
    ) -> None:
        """Pre-load lazy SM100 cuBLASLt cubins for pre-denoise and Step-0 entry GEMMs.

        Runs purely local zero-input matmuls (zero collectives, zero weight mutations) once
        during startup warmup so unseen prompt lengths (e.g. ``V00``) and closed-loop
        hetero-token row transitions (``M=9728`` on ``proj_in``) avoid multi-millisecond
        ``cuLibraryLoadData`` stalls during measured requests.
        """
        raw = os.environ.get("H3_PREWARM_PRE_DENOISE_GEMMS", "1").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return
        try:
            dev = self.device
        except StopIteration:
            return
        if dev.type != "cuda":
            return

        def _linear_meta(mod: object) -> tuple[torch.device, torch.dtype, int] | None:
            if mod is None:
                return None
            weight = getattr(mod, "weight", None)
            if not isinstance(weight, torch.Tensor) or weight.device.type != "cuda":
                return None
            in_features = getattr(mod, "in_features", None)
            if in_features is None:
                if weight.ndim < 2:
                    return None
                in_features = int(weight.shape[1])
            dtype = getattr(mod, "dtype", weight.dtype)
            if dtype not in (torch.float16, torch.bfloat16, torch.float32):
                return None
            return weight.device, dtype, int(in_features)

        ctx_meta = _linear_meta(getattr(self, "context_embedder", None))
        if ctx_meta is not None:
            ctx_dev, ctx_dtype, ctx_in = ctx_meta
            ctx_ms = (
                32,
                64,
                96,
                127,
                128,
                160,
                176,
                179,
                180,
                183,
                188,
                192,
                202,
                208,
                210,
                240,
                256,
                384,
                512,
            )
            x_ctx = torch.zeros((1, max(ctx_ms), ctx_in), dtype=ctx_dtype, device=ctx_dev)
            for m in ctx_ms:
                _ = self.context_embedder(x_ctx[:, :m])

        refiner = getattr(self, "token_refiner", None)
        ref_blocks = getattr(refiner, "refiner_blocks", None)
        if ref_blocks:
            block0 = getattr(ref_blocks[0], "_orig_mod", ref_blocks[0])
            local_ms = (
                8,
                16,
                28,
                32,
                45,
                51,
                53,
                64,
                80,
                96,
                128,
                176,
                183,
                188,
                192,
                202,
                208,
                256,
            )
            max_lm = max(local_ms)
            attn0 = getattr(block0, "attn", None)
            qkv0 = getattr(attn0, "qkv_proj", None)
            qkv_meta = (
                _linear_meta(qkv0)
                if qkv0 is not None and not getattr(qkv0, "reduce_output", False)
                else None
            )
            if qkv_meta is not None:
                q_dev, q_dtype, q_in = qkv_meta
                x_q = torch.zeros((1, max_lm, q_in), dtype=q_dtype, device=q_dev)
                for m in local_ms:
                    _ = qkv0(x_q[:, :m])

            to_out_list = getattr(attn0, "to_out", None)
            to_out0 = to_out_list[0] if to_out_list else None
            out_meta = (
                _linear_meta(to_out0)
                if to_out0 is not None and not getattr(to_out0, "reduce_output", False)
                else None
            )
            if out_meta is not None:
                o_dev, o_dtype, o_in = out_meta
                x_o = torch.zeros((1, max_lm, o_in), dtype=o_dtype, device=o_dev)
                for m in local_ms:
                    _ = to_out0(x_o[:, :m])

            ff0 = getattr(block0, "ff", None)
            down0 = getattr(ff0, "down_proj", None)
            gate0 = getattr(ff0, "gate_up_proj", None)
            ff_meta = (
                _linear_meta(gate0)
                if ff0 is not None
                and down0 is not None
                and not getattr(down0, "reduce_output", False)
                else None
            )
            if ff_meta is not None:
                f_dev, f_dtype, f_in = ff_meta
                x_f = torch.zeros((max_lm, f_in), dtype=f_dtype, device=f_dev)
                for m in local_ms:
                    _ = ff0(x_f[:m])

            if attn0 is not None and qkv_meta is not None:
                ref_heads = int(getattr(attn0, "local_num_attention_heads", 56))
                ref_head_dim = int(getattr(attn0, "head_dim", 128))
                sdpa_dev, sdpa_dtype, _ = qkv_meta
                if sdpa_dev.type == "cuda" and ref_heads > 0 and ref_head_dim > 0:
                    sdpa_ms = (64, 127, 128, 129, 130, 176, 192, 208, 256)
                    try:
                        q_sdpa = torch.zeros(
                            (1, ref_heads, max(sdpa_ms), ref_head_dim),
                            dtype=sdpa_dtype,
                            device=sdpa_dev,
                        )
                        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                            for m in sdpa_ms:
                                q_m = q_sdpa[:, :, :m, :]
                                _ = F.scaled_dot_product_attention(q_m, q_m, q_m, is_causal=False)
                    except RuntimeError:
                        warm_small_dense_sdpa(
                            sdpa_dev,
                            sdpa_dtype,
                            num_heads=ref_heads,
                            head_dim=ref_head_dim,
                            seq_lens=sdpa_ms,
                        )

        proj_dtype = getattr(self, "_projection_act_dtype", torch.float32)
        proj_in_meta = _linear_meta(getattr(self, "proj_in", None))
        if proj_in_meta is not None and proj_ms:
            p_dev, _p_dtype, p_in = proj_in_meta
            x_p = torch.zeros((1, max(proj_ms), p_in), dtype=proj_dtype, device=p_dev)
            for row_count in proj_ms:
                _ = self.proj_in(x_p[:, :row_count])

        audio_in_meta = _linear_meta(getattr(self, "audio_proj_in", None))
        if audio_in_meta is not None and audio_ms:
            a_dev, _a_dtype, a_in = audio_in_meta
            x_a = torch.zeros((1, max(audio_ms), a_in), dtype=proj_dtype, device=a_dev)
            for row_count in audio_ms:
                _ = self.audio_proj_in(x_a[:, :row_count])

        dit_blocks = getattr(self, "transformer_blocks", None)
        if dit_blocks and dit_local_ms:
            dit_blk0 = getattr(dit_blocks[0], "_orig_mod", dit_blocks[0])
            max_dm = max(dit_local_ms)
            if torch.cuda.is_available() and get_sm_version() == 100:
                for row_count in dit_local_ms:
                    try:
                        register_h3_tunable_tactics(row_count)
                    except Exception:
                        pass
            dit_attn0 = getattr(dit_blk0, "attn", None)
            dit_to_out_list = getattr(dit_attn0, "to_out", None)
            dit_to_out0 = dit_to_out_list[0] if dit_to_out_list else None
            dit_out_meta = (
                _linear_meta(dit_to_out0)
                if dit_to_out0 is not None and not getattr(dit_to_out0, "reduce_output", False)
                else None
            )
            if dit_out_meta is not None:
                do_dev, do_dtype, do_in = dit_out_meta
                x_do = torch.zeros((1, max_dm, do_in), dtype=do_dtype, device=do_dev)
                for m in dit_local_ms:
                    _ = dit_to_out0(x_do[:, :m])
            dit_ff0 = getattr(dit_blk0, "ff", None)
            dit_down0 = getattr(dit_ff0, "down_proj", None)
            dit_gate0 = getattr(dit_ff0, "gate_up_proj", None)
            dit_ff_meta = (
                _linear_meta(dit_gate0)
                if dit_ff0 is not None
                and dit_down0 is not None
                and not getattr(dit_down0, "reduce_output", False)
                else None
            )
            if dit_ff_meta is not None:
                df_dev, df_dtype, df_in = dit_ff_meta
                x_df = torch.zeros((max_dm, df_in), dtype=df_dtype, device=df_dev)
                for m in dit_local_ms:
                    _ = dit_ff0(x_df[:m])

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
        timestep_index_bounds: Optional[list[tuple[int, int]]] = None,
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
            if timestep_index_bounds is not None and len(timestep_index_bounds) != len(
                timestep_plan
            ):
                raise ValueError("timestep_index_bounds must match the length of timestep_plan.")
            cpu_pairs = cpu_timestep_plan if cpu_timestep_plan is not None else timestep_plan
            checked_bounds: dict[tuple[int, int | None], tuple[int, int]] = {}
            cached_adaln_by_idx: dict[tuple[int, int | None], torch.Tensor] = {}
            for step_i, ((unique_ts, ts_idx), (cpu_unique_ts, cpu_ts_idx)) in enumerate(
                zip(timestep_plan, cpu_pairs, strict=True)
            ):
                if ts_idx.shape != (sequence_length,):
                    raise ValueError(
                        "token_tags and timestep_indices must match the packed sequence length."
                    )
                ts_idx_ver = _tensor_version(ts_idx)
                idx_cache_key = (id(ts_idx), ts_idx_ver)
                if ts_idx.numel():
                    if timestep_index_bounds is not None:
                        idx_min, idx_max = timestep_index_bounds[step_i]
                    else:
                        bounds = checked_bounds.get(idx_cache_key)
                        if bounds is None:
                            bounds = (int(cpu_ts_idx.min().item()), int(cpu_ts_idx.max().item()))
                            checked_bounds[idx_cache_key] = bounds
                        idx_min, idx_max = bounds
                    if idx_min < 0 or idx_max >= cpu_unique_ts.shape[0]:
                        raise ValueError(
                            "timestep_indices contains an index outside the timestep table."
                        )
                key = (id(ts_idx), id(unique_ts))
                validated_timesteps[key] = (
                    ts_idx,
                    unique_ts,
                    ts_idx_ver,
                    _tensor_version(unique_ts),
                )
                if ts_idx.device == token_tags_nonneg.device:
                    cached_i32 = cached_adaln_by_idx.get(idx_cache_key)
                    if cached_i32 is None:
                        cached_i32 = (
                            (ts_idx * MINIMAX_H3_MODALITY_NUM + token_tags_nonneg)
                            .to(torch.int32)
                            .contiguous()
                        )
                        cached_adaln_by_idx[idx_cache_key] = cached_i32
                    adaln_indices_i32[key] = cached_i32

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

    def prepare_sharded_step_plan(
        self,
        static_context: MiniMaxH3StaticContext,
        *,
        token_tags: torch.Tensor,
        cpu_video_indices: torch.Tensor,
        cpu_audio_indices: torch.Tensor,
        cpu_text_indices: torch.Tensor,
        num_condition_video_rows: int = 0,
        num_condition_audio_rows: int = 0,
        condition_video_latents: Optional[torch.Tensor] = None,
        condition_audio_latents: Optional[torch.Tensor] = None,
        timestep_plan: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Optional[H3ShardedStepPlan]:
        """Build a sequence-sharded inter-step plan for Ulysses ranks.

        Returns ``None`` when sequence parallelism is inactive or any media projection is
        quantized (preserving full-sequence dynamic quantization scales).
        """
        self.reset_closed_loop_step_counter()
        if self.sharder.size <= 1:
            return None
        if any(
            module.has_any_quant
            for module in (
                self.proj_in,
                self.audio_proj_in,
                self.proj_out,
                self.audio_proj_out,
            )
        ):
            return None

        sequence_length = static_context.sequence_length
        layout_info = static_context.layout_info
        if layout_info is not None and layout_info.sequence_length != sequence_length:
            layout_info = None

        proj_dtype = self._projection_act_dtype
        return build_sharded_step_plan(
            sharder=self.sharder,
            sequence_length=sequence_length,
            token_tags=token_tags,
            cpu_video_indices=cpu_video_indices,
            cpu_audio_indices=cpu_audio_indices,
            cpu_text_indices=cpu_text_indices,
            num_condition_video_rows=num_condition_video_rows,
            num_condition_audio_rows=num_condition_audio_rows,
            text_embeds=static_context.text_embeds,
            rotary_emb=static_context.rotary_emb,
            backend=self._attn_backend,
            supports_key_padding_mask=self._supports_key_padding_mask,
            requires_trailing_padding=self._requires_trailing_padding,
            supports_valid_seq_len=self._supports_valid_seq_len,
            has_existing_padding=(
                layout_info.has_existing_padding if layout_info is not None else None
            ),
            valid_seq_len_if_padded=(
                layout_info.valid_seq_len_if_padded if layout_info is not None else None
            ),
            has_interior_padding=(
                layout_info.has_interior_padding if layout_info is not None else None
            ),
            token_tags_nonneg=(layout_info.token_tags_nonneg if layout_info is not None else None),
            condition_video_latents=condition_video_latents,
            condition_audio_latents=condition_audio_latents,
            project_cond_video=(
                (lambda rows: self.proj_in(rows.to(proj_dtype)))
                if condition_video_latents is not None
                else None
            ),
            project_cond_audio=(
                (lambda rows: self.audio_proj_in(rows.to(proj_dtype)))
                if condition_audio_latents is not None
                else None
            ),
            timestep_plan=timestep_plan,
            adaln_indices_i32_map=(
                layout_info.adaln_indices_i32 if layout_info is not None else None
            ),
            modality_num=MINIMAX_H3_MODALITY_NUM,
        )

    def prepare_adaln_plan(
        self,
        unique_timesteps_per_step: list[torch.Tensor],
        *,
        schedule_key: Optional[Hashable] = None,
    ) -> Optional[list[MiniMaxH3StepAdaLN]]:
        """Batch cross-step ``adaln_proj`` and ``norm_out`` projections once per request.

        Because each step's modulation depends only on the deterministic schedule in
        ``row_timestep_plan``, running one batched GEMM per block over all unique
        step timesteps reads the ~26 GB of AdaLN weights once instead of once per
        denoising step. Immutable tables are cached by ``(schedule, model_state,
        dtype, device)`` via ``adaln_plan_cache`` while keeping request-specific
        row indices and dynamic fallback intact. Quantized linear layers fall back
        to per-step projection so per-step dynamic quantization scales are unchanged.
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

        def _compute_plan() -> list[MiniMaxH3StepAdaLN]:
            all_ts = torch.cat(unique_timesteps_per_step, dim=0)
            per_step_tproj = (
                self.time_proj(all_ts)
                .to(self.time_embedder.linear_1.weight.dtype)
                .split(counts, dim=0)
            )
            per_step_temb = [self.time_embedder(tp) for tp in per_step_tproj]
            all_temb = torch.cat(per_step_temb, dim=0)
            all_silu_fp32 = F.silu(all_temb)
            silu_by_dtype: dict[torch.dtype, torch.Tensor] = {}

            def _silu_for(dtype: torch.dtype) -> torch.Tensor:
                cached = silu_by_dtype.get(dtype)
                if cached is None:
                    cached = all_silu_fp32.to(dtype)
                    silu_by_dtype[dtype] = cached
                return cached

            mod_cols = 6 * self.config.hidden_size
            mod_counts = [n_t * MINIMAX_H3_MODALITY_NUM for n_t in counts]
            all_block_splits = [
                raw_block.adaln_proj.linear(_silu_for(raw_block.adaln_proj.linear.dtype))
                .reshape(total_t * MINIMAX_H3_MODALITY_NUM, mod_cols)
                .split(mod_counts, dim=0)
                for raw_block in raw_blocks
            ]
            per_step_norm_out_mod = [
                raw_norm_out.linear(silu_step)
                for silu_step in _silu_for(raw_norm_out.linear.dtype).split(counts, dim=0)
            ]

            return [
                MiniMaxH3StepAdaLN(
                    temb=temb,
                    block_mods=tuple(_normalize_adaln_mod_rows(m) for m in block_mods),
                    norm_out_mod=nmod,
                )
                for temb, block_mods, nmod in zip(
                    per_step_temb,
                    zip(*all_block_splits, strict=True),
                    per_step_norm_out_mod,
                    strict=True,
                )
            ]

        return get_adaln_plan_cache(self).get_or_compute(
            self,
            unique_timesteps_per_step,
            _compute_plan,
            schedule_key=schedule_key,
            raw_blocks=raw_blocks,
            raw_norm_out=raw_norm_out,
        )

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
        stack_cache: Any = None,
        sharded_plan: Optional[H3ShardedStepPlan] = None,
        *,
        step_context: Any = None,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
        """Predict packed velocities using native conditioning and normalized attention time.

        ``conditioning_timesteps`` is the unique H3 time table for AdaLN;
        ``timestep`` is descending noise in [0, 1] for attention/graph scheduling.
        """
        del attention_kwargs, stack_cache, step_context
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

        precomputed_norm1_hidden: Optional[torch.Tensor] = None
        if sharded_plan is not None:
            if static_context is None:
                raise ValueError("static_context is required when sharded_plan is provided.")
            if static_context.sequence_length != sequence_length:
                raise ValueError(
                    "static_context RoPE length must match the packed sequence length."
                )
            if sharded_plan.sequence_length != sequence_length:
                raise ValueError("sharded_plan sequence length must match static_context.")
            if sharded_plan.sharder is not self.sharder:
                raise ValueError("sharded_plan must belong to this transformer's sharder.")
            if (
                hidden_states.shape[0] != sharded_plan.batch_size
                or audio_hidden_states.shape[0] != sharded_plan.batch_size
            ):
                raise ValueError("sharded_plan batch size must match input latents.")
            if hidden_states.shape[1] != sharded_plan.num_local_video:
                raise ValueError(
                    f"Expected {sharded_plan.num_local_video} local video rows, "
                    f"got {hidden_states.shape[1]}."
                )
            if audio_hidden_states.shape[1] != sharded_plan.num_local_audio:
                raise ValueError(
                    f"Expected {sharded_plan.num_local_audio} local audio rows, "
                    f"got {audio_hidden_states.shape[1]}."
                )
            cached_step = sharded_plan.get_step_indices(timestep_indices, conditioning_timesteps)
            if cached_step is not None:
                adaln_indices, timestep_indices_for_norm = cached_step
            else:
                self._validate_layout(
                    sequence_length,
                    token_tags,
                    timestep_indices,
                    conditioning_timesteps,
                    skip_token_tags=layout_info is not None,
                    skip_timestep_indices=False,
                )
                timestep_indices_for_norm = sharded_plan.shard_row_tensor(
                    timestep_indices, pad_value=0
                )
                adaln_indices = (
                    timestep_indices_for_norm * MINIMAX_H3_MODALITY_NUM
                    + sharded_plan.token_tags_nonneg_local
                ).to(torch.int32)
            video_embeds = (
                self.proj_in(hidden_states.to(self._projection_act_dtype))
                if sharded_plan.num_local_video > 0
                else None
            )
            audio_embeds = (
                self.audio_proj_in(audio_hidden_states.to(self._projection_act_dtype))
                if sharded_plan.num_local_audio > 0
                else None
            )
            _fp32_step_boundary = (
                step_boundary_fp32_pack_enabled()
                and sharded_plan.model_dtype == torch.bfloat16
                and self._projection_act_dtype == torch.float32
                and len(self.transformer_blocks) > 0
                and _supports_xblk_adaln(self.transformer_blocks[0])
            )
            _fp32_pack_entry = _fp32_step_boundary and (
                sharded_plan.full_rank_video_only or sharded_plan.full_rank_audio_only
            )
            _fp32_mixed_pack_entry = (
                _fp32_step_boundary
                and not _fp32_pack_entry
                and sharded_plan.packed_work_buf is not None
                and sharded_plan.packed_work_buf.ndim == 3
                and sharded_plan.packed_work_buf.shape[0] == 1
                and precomputed_adaln is not None
                and (sharded_plan.num_local_video > 0 or sharded_plan.num_local_audio > 0)
                and (sharded_plan.num_local_video == 0 or sharded_plan.video_pack_contiguous)
                and (sharded_plan.num_local_audio == 0 or sharded_plan.audio_pack_contiguous)
                and not (
                    torch.is_grad_enabled()
                    and (
                        sharded_plan.packed_work_buf.requires_grad
                        or (video_embeds is not None and video_embeds.requires_grad)
                        or (audio_embeds is not None and audio_embeds.requires_grad)
                    )
                )
            )
            if _fp32_mixed_pack_entry:
                sharded_plan.prepare_local_runtime_state()
                block0 = getattr(
                    self.transformer_blocks[0], "_orig_mod", self.transformer_blocks[0]
                )
                block0_mod = precomputed_adaln.block_mods[0]
                v_start = sharded_plan.video_pack_start if sharded_plan.num_local_video > 0 else 0
                v_end = sharded_plan.video_pack_end if sharded_plan.num_local_video > 0 else 0
                a_start = sharded_plan.audio_pack_start if sharded_plan.num_local_audio > 0 else 0
                a_end = sharded_plan.audio_pack_end if sharded_plan.num_local_audio > 0 else 0
                packed_hidden_states, precomputed_norm1_hidden = h3_norm_mod_pack_fp32(
                    sharded_plan.packed_work_buf,
                    video_embeds,
                    audio_embeds,
                    v_start,
                    v_end,
                    a_start,
                    a_end,
                    block0.norm1.weight,
                    block0_mod,
                    adaln_indices,
                    block0.norm1.variance_epsilon,
                    1,
                    0,
                )
            else:
                packed_hidden_states = sharded_plan.pack_local(
                    video_embeds, audio_embeds, allow_fp32_out=_fp32_pack_entry
                )
            if precomputed_adaln is not None:
                temb = precomputed_adaln.temb
            else:
                temb = self.time_proj(conditioning_timesteps)
                temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
            rotary_emb = sharded_plan.rotary_emb_local
            key_padding_mask = sharded_plan.key_padding_mask
            valid_seq_len = sharded_plan.valid_seq_len
            padded_token_tags = sharded_plan.padded_token_tags
        else:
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
                static_context = self.prepare_static_context(
                    encoder_hidden_states,
                    position_ids,
                )

            if static_context.sequence_length != sequence_length:
                raise ValueError(
                    "static_context RoPE length must match the packed sequence length."
                )

            if static_context.text_embeds.shape[1] != text_indices.numel():
                raise ValueError(
                    "text_indices must contain one entry for every cached text embedding."
                )

            video_embeds = self.proj_in(hidden_states.to(self._projection_act_dtype))
            audio_embeds = self.audio_proj_in(audio_hidden_states.to(self._projection_act_dtype))
            text_embeds = static_context.text_embeds
            if (
                layout_info is not None
                and layout_info.pack_kind == "t2va"
                and video_embeds.shape[1] == layout_info.n_video
                and audio_embeds.shape[1] == layout_info.n_audio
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
                    packed_hidden_states = packed_hidden_states.index_copy(
                        1, text_indices, text_embeds
                    )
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
                self._attn_backend,
                self._supports_key_padding_mask,
                self._requires_trailing_padding,
                supports_valid_seq_len=self._supports_valid_seq_len,
                has_existing_padding=(
                    layout_info.has_existing_padding if layout_info is not None else None
                ),
                valid_seq_len_if_padded=(
                    layout_info.valid_seq_len_if_padded if layout_info is not None else None
                ),
                has_interior_padding=(
                    layout_info.has_interior_padding if layout_info is not None else None
                ),
            )

        attention_inputs = {} if vsa_metadata is None else {"vsa_metadata": vsa_metadata}
        if self._uses_deco:
            attention_inputs["token_tags"] = padded_token_tags
        blocks = self.transformer_blocks
        n_blocks = len(blocks)
        if n_blocks == 0:
            first_xblk_adaln = False
            all_xblk_adaln = False
            all_opaque_overlap = False
        elif _env_block_caps_cache_enabled():
            caps_key = tuple(id(b) for b in blocks)
            caps_cached = getattr(self, "_block_caps_cache", None)
            if caps_cached is not None and caps_cached[0] == caps_key:
                first_xblk_adaln, all_xblk_adaln, all_opaque_overlap = caps_cached[1]
            else:
                first_xblk_adaln = _supports_xblk_adaln(blocks[0])
                all_xblk_adaln = first_xblk_adaln and all(
                    _supports_xblk_adaln(b) for b in blocks[1:]
                )
                all_opaque_overlap = all(_supports_opaque_overlap_slot(b) for b in blocks)
                self._block_caps_cache = (
                    caps_key,
                    (first_xblk_adaln, all_xblk_adaln, all_opaque_overlap),
                )
        else:
            first_xblk_adaln = _supports_xblk_adaln(blocks[0])
            all_xblk_adaln = first_xblk_adaln and all(_supports_xblk_adaln(b) for b in blocks[1:])
            all_opaque_overlap = all(_supports_opaque_overlap_slot(b) for b in blocks)

        _trunk_bf16_entry = packed_hidden_states.dtype == torch.bfloat16 or (
            sharded_plan is not None
            and packed_hidden_states.dtype == torch.float32
            and n_blocks > 0
            and first_xblk_adaln
        )
        can_defer = _trunk_bf16_entry and n_blocks >= 2 and all_xblk_adaln
        pending_ff: Optional[torch.Tensor] = None
        pending_gate: Optional[torch.Tensor] = None
        block_mods: tuple[Optional[torch.Tensor], ...] = (
            precomputed_adaln.block_mods if precomputed_adaln is not None else (None,) * n_blocks
        )
        if (
            packed_hidden_states.is_cuda
            and torch.cuda.is_available()
            and get_sm_version() == 100
            and _trunk_bf16_entry
            and packed_hidden_states.ndim == 3
            and self.sharder.size > 1
        ):
            tactic_m = int(packed_hidden_states.shape[0] * packed_hidden_states.shape[1])
            if _env_block_caps_cache_enabled():
                seen_tactic_m = getattr(self, "_registered_tunable_m", None)
                if seen_tactic_m is None:
                    seen_tactic_m = set()
                    self._registered_tunable_m = seen_tactic_m
                if tactic_m not in seen_tactic_m:
                    register_h3_tunable_tactics(tactic_m)
                    seen_tactic_m.add(tactic_m)
            else:
                register_h3_tunable_tactics(tactic_m)
        use_opaque_valid_seq_len = (
            self.sharder.size > 1
            and bool(self.sharder.group_name)
            and key_padding_mask is None
            and not self._uses_deco
            and vsa_metadata is None
            and packed_hidden_states.is_cuda
            and _trunk_bf16_entry
            and packed_hidden_states.ndim == 3
            and packed_hidden_states.shape[0] == 1
            and packed_hidden_states.shape[1] >= 256
            and not (torch.is_grad_enabled() and packed_hidden_states.requires_grad)
            and n_blocks > 0
            and all_opaque_overlap
        )
        block_valid_seq_len = None if use_opaque_valid_seq_len else valid_seq_len
        block_temb = (
            temb[:1]
            if (precomputed_adaln is not None and temb.ndim >= 1 and temb.shape[0] > 1)
            else temb
        )
        mark_seq_dynamic = (
            packed_hidden_states.is_cuda
            and packed_hidden_states.ndim == 3
            and packed_hidden_states.shape[1] >= 256
            and self.sharder.size > 1
            and not torch.compiler.is_compiling()
        )
        if mark_seq_dynamic:
            _mark_dim_dynamic(adaln_indices, 0)
            _mark_dim_dynamic(rotary_emb[0], 0)
            _mark_dim_dynamic(rotary_emb[1], 0)
        cl_ctrl = self._closed_loop_controller
        cl_armed = False
        cl_step = -1
        if use_opaque_valid_seq_len and cl_ctrl is not None and not torch.compiler.is_compiling():
            if self._closed_loop_need_begin_request:
                cl_ctrl.begin_request()
                self._closed_loop_need_begin_request = False
            cl_step = self._closed_loop_step_counter
            self._closed_loop_step_counter += 1
            cl_armed = bool(cl_ctrl.before_step(cl_step))

        for block_idx, (block, block_mod) in enumerate(
            zip(self.transformer_blocks, block_mods, strict=True)
        ):
            if mark_seq_dynamic:
                _mark_dim_dynamic(packed_hidden_states, 1)
                if pending_ff is not None:
                    _mark_dim_dynamic(pending_ff, 1)
                if block_idx == 0 and precomputed_norm1_hidden is not None:
                    _mark_dim_dynamic(precomputed_norm1_hidden, 1)
            block_kwargs = dict(valid_seq_len=block_valid_seq_len, **attention_inputs)
            if block_mod is not None:
                block_kwargs["precomputed_mod"] = block_mod
            if block_idx == 0 and precomputed_norm1_hidden is not None:
                block_kwargs["precomputed_norm1_hidden"] = precomputed_norm1_hidden
            if can_defer:
                packed_hidden_states, pending_ff, pending_gate = block(
                    packed_hidden_states,
                    block_temb,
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
                packed_hidden_states = block(
                    packed_hidden_states,
                    block_temb,
                    adaln_indices,
                    rotary_emb,
                    key_padding_mask,
                    timestep,
                    **block_kwargs,
                )

        if cl_armed and cl_ctrl is not None:
            local_rows_now = int(packed_hidden_states.shape[1])
            if sharded_plan is not None and len(sharded_plan.rank_rows) == self.sharder.size:
                cl_rank_rows = tuple(int(r) for r in sharded_plan.rank_rows)
                cl_s_valid = (
                    int(sharded_plan.valid_seq_len)
                    if sharded_plan.valid_seq_len is not None
                    else int(sharded_plan.sequence_length)
                )
            else:
                active_shard = get_active_ulysses_token_shard(
                    self.sharder.group_name,
                    local_rows=local_rows_now,
                    batch=int(packed_hidden_states.shape[0]),
                    world_size=self.sharder.size,
                )
                if active_shard is not None and len(active_shard.rank_rows) == self.sharder.size:
                    cl_rank_rows = tuple(int(r) for r in active_shard.rank_rows)
                    cl_s_valid = (
                        int(valid_seq_len)
                        if valid_seq_len is not None
                        else int(active_shard.s_total)
                    )
                else:
                    cl_rank_rows = tuple(local_rows_now for _ in range(self.sharder.size))
                    cl_s_valid = (
                        int(valid_seq_len)
                        if valid_seq_len is not None
                        else int(local_rows_now * self.sharder.size)
                    )
            cl_ctrl.after_step(cl_step, rank_rows=cl_rank_rows, s_valid=cl_s_valid)

        norm_out_mod = precomputed_adaln.norm_out_mod if precomputed_adaln is not None else None
        if pending_ff is not None:
            packed_hidden_states = self.norm_out(
                packed_hidden_states,
                temb,
                timestep_indices_for_norm,
                precomputed_mod=norm_out_mod,
                prev_residual_add=(pending_ff, pending_gate, adaln_indices),
                out_dtype=self._projection_act_dtype if sharded_plan is not None else None,
            )
        else:
            packed_hidden_states = self.norm_out(
                packed_hidden_states,
                temb,
                timestep_indices_for_norm,
                precomputed_mod=norm_out_mod,
            )
        if sharded_plan is not None:
            video_hidden, audio_hidden = sharded_plan.extract_local_hidden(packed_hidden_states)
            if video_hidden is not None:
                video_output = self.proj_out(video_hidden.to(self._projection_act_dtype))
            else:
                video_output = packed_hidden_states.new_empty(
                    (sharded_plan.batch_size, 0, self.proj_out.out_features),
                    dtype=self._projection_act_dtype,
                )
            if audio_hidden is not None:
                audio_output = self.audio_proj_out(audio_hidden.to(self._projection_act_dtype))
            else:
                audio_output = packed_hidden_states.new_empty(
                    (sharded_plan.batch_size, 0, self.audio_proj_out.out_features),
                    dtype=self._projection_act_dtype,
                )
        else:
            packed_hidden_states = self.sharder.gather(
                packed_hidden_states,
                dim=1,
                unpad_to=sequence_length,
            )
            if not self.proj_out.has_any_quant and not self.audio_proj_out.has_any_quant:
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
                video_output = self.proj_out(video_hidden.to(self._projection_act_dtype))
                audio_output = self.audio_proj_out(audio_hidden.to(self._projection_act_dtype))
            else:
                video_output = self.proj_out(
                    packed_hidden_states.to(self._projection_act_dtype)
                ).index_select(1, video_indices)
                audio_output = self.audio_proj_out(
                    packed_hidden_states.to(self._projection_act_dtype)
                ).index_select(1, audio_indices)

        if not return_dict:
            return video_output, audio_output
        return MiniMaxH3TransformerOutput(
            sample=video_output,
            audio_sample=audio_output,
        )

    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        load_transformer_weights(self, weights)
        invalidate_adaln_plan_cache(self)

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
        invalidate_adaln_plan_cache(self)
