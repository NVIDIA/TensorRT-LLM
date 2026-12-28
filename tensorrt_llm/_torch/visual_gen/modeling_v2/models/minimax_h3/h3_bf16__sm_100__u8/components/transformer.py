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
from collections import OrderedDict
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import AttentionConfig

from .....catalog.attention import KeyPadding
from ...components.mlp import GatedMLP
from ...ops.vsa import H3VSAMetadata
from ...weights import load_transformer_weights, map_runtime_lora_names
from ..ops.adaln import gate_res_norm_mod as h3_gate_res_norm_mod
from ..ops.adaln import gate_res_norm_mod_ext as h3_gate_res_norm_mod_ext
from ..ops.adaln import gate_res_norm_mod_final as h3_gate_res_norm_mod_final
from ..ops.adaln import gate_res_norm_mod_final_fp32 as h3_gate_res_norm_mod_final_fp32
from ..ops.adaln import h3_adaln_supported
from ..ops.adaln import norm_mod as h3_norm_mod
from ..ops.linear import register_h3_to_out_tunable_tactic
from ..ops.target_policy import get_target_policy
from ..ops.ulysses_qkv import set_active_ulysses_shard_rows
from .attention import (
    MiniMaxH3Attention,
    MiniMaxH3RotaryPosEmbed,
    MiniMaxH3VSAAttention,
    _dense_attention_model_config,
)
from .dense_attention import (
    key_padding,
    no_cudnn_sdpa_enabled,
    pre_refiner_opt_enabled,
    uses_deco_attention,
)
from .linear import Linear
from .norm import RMSNorm
from .sequence_sharder import (
    H3SequenceSharder,
    H3ShardedStepPlan,
    build_sharded_step_plan,
    format_shard_rows_spec,
    shard_dit_inputs,
    shard_refiner_inputs,
)

MINIMAX_H3_MODALITY_NUM = 3
_DEFAULT_REFINER_LOCAL_MAX_SEQ = 2048
_DEFAULT_ADALN_CACHE_MAX_ENTRIES = 4


def _pre_adaln_cache_enabled() -> bool:
    """Exact schedule-keyed reuse cache for ``prepare_adaln_plan()``.

    Bit-identical (0 ULP) to recomputing ``prepare_adaln_plan()`` because AdaLN
    modulation tables depend solely on the deterministic timestep schedule and
    frozen model weights (never on prompt embeddings or packed row indices).
    Enabled by default when ``pre_refiner_opt_enabled()`` is True; opt out via
    ``H3_ENABLE_PRE_ADALN_CACHE=0`` or ``H3_DISABLE_PRE_ADALN_CACHE=1``.
    """
    if not pre_refiner_opt_enabled():
        return False
    disable = os.environ.get("H3_DISABLE_PRE_ADALN_CACHE")
    if disable is not None and disable.strip().lower() in ("1", "true", "yes", "on"):
        return False
    raw = os.environ.get("H3_ENABLE_PRE_ADALN_CACHE")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _pre_adaln_cache_max_entries() -> int:
    raw = os.environ.get("H3_PRE_ADALN_CACHE_MAX_ENTRIES")
    if raw is None or not raw.strip():
        return _DEFAULT_ADALN_CACHE_MAX_ENTRIES
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return _DEFAULT_ADALN_CACHE_MAX_ENTRIES


def _refiner_local_opt_enabled() -> bool:
    """Opt-in local replicated TokenRefiner (disabled by default: changing Ulysses-8
    M=S/8 GEMMs to replicated M=S GEMMs alters BF16 accumulation order on butterfly-sensitive
    prompts; keeping Ulysses-8 with key_padding_mask=None -> FlashInfer CuTe-DSL SDPA
    already eliminates the 45-290 ms SM100 cuDNN SDPA JIT while preserving bit-exact V11 parity)."""
    if not pre_refiner_opt_enabled():
        return False
    raw = os.environ.get("H3_ENABLE_REFINER_LOCAL")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _refiner_local_max_seq() -> int:
    raw = os.environ.get("H3_REFINER_LOCAL_MAX_SEQ")
    if raw is None or not raw.strip():
        return _DEFAULT_REFINER_LOCAL_MAX_SEQ
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return _DEFAULT_REFINER_LOCAL_MAX_SEQ


def _pre_adaln_batch_enabled() -> bool:
    """Opt-in cross-step batching of ``time_embedder`` (disabled by default: at 50 steps
    batching M=3 -> M=140 alters cuBLAS BF16 accumulation order and drives butterfly LPIPS
    regressions on V03/V11; keeping per-step execution is 100% bit-exact with combine-v2)."""
    if not pre_refiner_opt_enabled():
        return False
    raw = os.environ.get("H3_ENABLE_PRE_ADALN_BATCH")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _pre_norm_out_batch_enabled() -> bool:
    """Opt-in cross-step batching of ``norm_out.linear`` (disabled by default: batching
    N=14336, K=3584 from M=3 to M=140 shifts norm_out_mod by 1 BF16 ULP, which doubles
    trajectory divergence on butterfly-sensitive prompts; time_embedder batching is bit-exact)."""
    if not _pre_adaln_batch_enabled():
        return False
    raw = os.environ.get("H3_ENABLE_PRE_NORM_OUT_BATCH")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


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
        self._fused_adaln = h3_adaln_supported(hidden_size, model_config.torch_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        timestep_indices: torch.Tensor,
        precomputed_mod: Optional[torch.Tensor] = None,
        *,
        prev_residual_add: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        output_dtype: Optional[torch.dtype] = None,
        row_offset: int = 0,
        out_rows: Optional[int] = None,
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
                if output_dtype == torch.float32:
                    return h3_gate_res_norm_mod_final_fp32(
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
                        row_offset=row_offset,
                        out_rows=out_rows,
                    )
                out = h3_gate_res_norm_mod_final(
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
                    row_offset=row_offset,
                    out_rows=out_rows,
                )
                return (
                    out
                    if output_dtype is None or out.dtype == output_dtype
                    else out.to(output_dtype)
                )
            if row_offset != 0 or out_rows is not None:
                end = hidden_states.shape[-2] if out_rows is None else row_offset + out_rows
                hidden_states = hidden_states[:, row_offset:end]
                prev_ff = prev_ff[:, row_offset:end]
                adaln_indices = adaln_indices[row_offset:end]
                timestep_indices = timestep_indices[row_offset:end]
            hidden_states = hidden_states + prev_gate.index_select(0, adaln_indices) * prev_ff
        else:
            if row_offset != 0 or out_rows is not None:
                end = hidden_states.shape[-2] if out_rows is None else row_offset + out_rows
                hidden_states = hidden_states[:, row_offset:end]
                timestep_indices = timestep_indices[row_offset:end]
            if (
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
                out = h3_norm_mod(
                    hidden_states,
                    self.norm.weight,
                    mod_out,
                    idx,
                    self.norm.variance_epsilon,
                    1,
                    0,
                )
                return (
                    out
                    if output_dtype is None or out.dtype == output_dtype
                    else out.to(output_dtype)
                )
        shift, scale = mod_out.chunk(2, dim=-1)
        hidden_states = _norm_2d(self.norm, hidden_states)
        out = hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )
        return out if output_dtype is None or out.dtype == output_dtype else out.to(output_dtype)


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
        bypass_ulysses: bool = False,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            _norm_2d(self.norm1, hidden_states),
            key_padding_mask=key_padding_mask,
            valid_seq_len=valid_seq_len,
            bypass_ulysses=bypass_ulysses,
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
    ) -> None:
        super().__init__()
        self._attn_backend = model_config.attention.backend.upper()
        self._attn_recipe = getattr(model_config.attention, "quant_attention_config", None)
        quant_cfg = getattr(model_config, "quant_config", None)
        quant_algo = getattr(quant_cfg, "quant_algo", None) if quant_cfg is not None else None
        self._is_unquantized = quant_algo is None
        self._supports_key_padding_mask = takes_key_padding_mask(model_config.attention)
        self.sharder = H3SequenceSharder(
            model_config.visual_gen_mapping,
            num_attention_heads=num_attention_heads,
        )
        self._use_async_ulysses = bool(
            self.sharder.size > 1
            and getattr(getattr(model_config, "parallel", None), "async_ulysses", False)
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

        def _inner_attn(block: MiniMaxH3TokenRefinerBlock):
            attn = block.attn.attn
            return getattr(attn, "inner", attn)

        self._can_run_local_replicated = (
            self._attn_backend in ("FLASHINFER", "VANILLA", "FA4")
            and self._attn_recipe is None
            and self._is_unquantized
            and not self._use_async_ulysses
            and all(
                getattr(_inner_attn(block), "sol", None) is None
                and not getattr(_inner_attn(block), "deco", False)
                for block in self.refiner_blocks
            )
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        if (
            self._can_run_local_replicated
            and _refiner_local_opt_enabled()
            and seq_len <= _refiner_local_max_seq()
        ):
            for block in self.refiner_blocks:
                hidden_states = block(hidden_states, bypass_ulysses=True)
            return _norm_2d(self.final_norm, hidden_states)

        hidden_states, key_padding_mask, valid_seq_len = shard_refiner_inputs(
            hidden_states, self.sharder, self._attn_backend, self._supports_key_padding_mask
        )
        if (
            key_padding_mask is not None
            and valid_seq_len is not None
            and self._attn_backend == "FLASHINFER"
            and self._attn_recipe is None
            and no_cudnn_sdpa_enabled()
        ):
            key_padding_mask = None
        for block in self.refiner_blocks:
            hidden_states = block(
                hidden_states,
                key_padding_mask=key_padding_mask,
                valid_seq_len=valid_seq_len,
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
        prev_ff_output: Optional[torch.Tensor] = None,
        prev_gate_mlp: Optional[torch.Tensor] = None,
        defer_mlp_residual: bool = False,
        shard_rows: Optional[tuple[int, ...]] = None,
        shard_rows_spec: str = "",
        shard_row_offset: int = -1,
        shard_total_seq: int = -1,
        shard_total_anchor: Optional[torch.Tensor] = None,
        valid_seq_anchor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eff_valid_seq_len = (
            valid_seq_anchor.shape[0] - _VALID_SEQ_ANCHOR_OFFSET
            if valid_seq_anchor is not None
            else valid_seq_len
        )
        eff_shard_total_seq = (
            shard_total_anchor.shape[0] if shard_total_anchor is not None else shard_total_seq
        )
        if self._fused_adaln and hidden_states.dtype == torch.bfloat16:
            return self._forward_fused_adaln(
                hidden_states,
                temb,
                adaln_indices,
                rotary_emb,
                key_padding_mask,
                timestep,
                eff_valid_seq_len,
                vsa_metadata,
                token_tags,
                precomputed_mod=precomputed_mod,
                prev_ff_output=prev_ff_output,
                prev_gate_mlp=prev_gate_mlp,
                defer_mlp_residual=defer_mlp_residual,
                shard_rows=shard_rows,
                shard_rows_spec=shard_rows_spec,
                shard_row_offset=shard_row_offset,
                shard_total_seq=eff_shard_total_seq,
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
        if isinstance(self.attn, MiniMaxH3VSAAttention):
            attn_out = self.attn(
                norm_hidden_states,
                rotary_emb,
                key_padding_mask,
                timestep,
                eff_valid_seq_len,
                vsa_metadata=vsa_metadata,
                token_tags=token_tags,
                shard_rows=shard_rows,
                shard_rows_spec=shard_rows_spec,
            )
        else:
            attn_out = self.attn(
                norm_hidden_states,
                rotary_emb,
                key_padding_mask,
                timestep,
                eff_valid_seq_len,
                vsa_metadata=vsa_metadata,
                token_tags=token_tags,
                shard_rows=shard_rows,
                shard_rows_spec=shard_rows_spec,
                shard_row_offset=shard_row_offset,
                shard_total_seq=eff_shard_total_seq,
            )
        hidden_states = residual + gate_msa.index_select(0, adaln_indices) * attn_out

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
        prev_ff_output: Optional[torch.Tensor] = None,
        prev_gate_mlp: Optional[torch.Tensor] = None,
        defer_mlp_residual: bool = False,
        shard_rows: Optional[tuple[int, ...]] = None,
        shard_rows_spec: str = "",
        shard_row_offset: int = -1,
        shard_total_seq: int = -1,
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
        if isinstance(self.attn, MiniMaxH3VSAAttention):
            attn_output = self.attn(
                norm_hidden_states,
                rotary_emb,
                key_padding_mask,
                timestep,
                valid_seq_len,
                vsa_metadata=vsa_metadata,
                token_tags=token_tags,
                shard_rows=shard_rows,
                shard_rows_spec=shard_rows_spec,
            )
        else:
            attn_output = self.attn(
                norm_hidden_states,
                rotary_emb,
                key_padding_mask,
                timestep,
                valid_seq_len,
                vsa_metadata=vsa_metadata,
                token_tags=token_tags,
                shard_rows=shard_rows,
                shard_rows_spec=shard_rows_spec,
                shard_row_offset=shard_row_offset,
                shard_total_seq=shard_total_seq,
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


def _mark_dynamic_dim(tensor: Optional[torch.Tensor], dim: int) -> None:
    """Mark a sequence dimension dynamic on Call #1 so cold prompt lengths never recompile."""
    if tensor is None or not isinstance(tensor, torch.Tensor):
        return
    norm_dim = dim if dim >= 0 else tensor.ndim + dim
    if norm_dim < 0 or norm_dim >= tensor.ndim:
        return
    if tensor.shape[norm_dim] < 2:
        return
    dynamo = getattr(torch, "_dynamo", None)
    maybe_mark = getattr(dynamo, "maybe_mark_dynamic", None) if dynamo is not None else None
    if maybe_mark is not None:
        maybe_mark(tensor, norm_dim)


_VALID_SEQ_ANCHORS: dict[tuple[torch.device, int, bool], torch.Tensor] = {}
_VALID_SEQ_ANCHOR_MAX_ENTRIES = 16
# Offset valid_seq_anchor's length strictly above s_pad (0 <= s_pad - valid_seq_len < 128
# for all supported seq_pad_align <= 128) so shard_total_anchor.shape[0] and
# valid_seq_anchor.shape[0] never collide when pad == 0 (e.g. S % 16 == 0).
_VALID_SEQ_ANCHOR_OFFSET = 128


def _get_valid_seq_anchor(device: torch.device, valid_seq_len: int) -> torch.Tensor:
    """Return a tiny cached contiguous 1D anchor tensor of shape ``(valid_seq_len + 128,)``.

    Passing ``valid_seq_len`` via ``valid_seq_anchor.shape[0] - _VALID_SEQ_ANCHOR_OFFSET``
    makes it a Dynamo ``SymInt`` on Call #1 (even with ``torch.compile(..., dynamic=None)``
    and a single disjoint warmup request) while preventing input-dimension aliasing with
    ``shard_total_anchor`` when ``pad == 0``.
    """
    key = (device, int(valid_seq_len), torch.is_inference_mode_enabled())
    anchor = _VALID_SEQ_ANCHORS.get(key)
    if anchor is None:
        if len(_VALID_SEQ_ANCHORS) >= _VALID_SEQ_ANCHOR_MAX_ENTRIES:
            _VALID_SEQ_ANCHORS.clear()
        anchor = torch.empty(
            (int(valid_seq_len) + _VALID_SEQ_ANCHOR_OFFSET,),
            dtype=torch.int8,
            device=device,
        )
        _VALID_SEQ_ANCHORS[key] = anchor
    _mark_dynamic_dim(anchor, 0)
    return anchor


class MiniMaxH3Transformer3DModel(BaseDiffusionModel):
    """MiniMax-H3's packed single-stream joint audio-video transformer.

    Args:
        model_config: VisualGen configuration containing the checkpoint
            architecture, dtype, distributed mapping, and loading settings.
    """

    map_runtime_lora_names = staticmethod(map_runtime_lora_names)

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        *,
        attention_cls: type[MiniMaxH3Attention] | None = None,
    ) -> None:
        super().__init__(model_config)
        self._attn_backend = getattr(model_config.attention, "backend", "VANILLA")
        padding = key_padding(model_config.attention)
        self._supports_key_padding_mask = padding is not KeyPadding.NONE
        self._requires_trailing_padding = padding is KeyPadding.PREFIX
        self._uses_deco = uses_deco_attention(model_config.attention)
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
        self.sharder = H3SequenceSharder(
            model_config.visual_gen_mapping,
            num_attention_heads=num_attention_heads,
            allow_asymmetric=bool(get_target_policy().default_asym_shard)
            and not bool(getattr(getattr(model_config, "parallel", None), "async_ulysses", False)),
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

        self._adaln_plan_cache: OrderedDict[tuple, list[MiniMaxH3StepAdaLN]] = OrderedDict()
        self._adaln_cache_stats: dict[str, int] = {"hits": 0, "misses": 0, "evictions": 0}
        self.apply_quant_config_exclude_modules()

    def clear_adaln_cache(self) -> None:
        """Release cached schedule-keyed AdaLN modulation tables."""
        cache = getattr(self, "_adaln_plan_cache", None)
        if cache is not None:
            cache.clear()

    def adaln_cache_stats(self) -> dict[str, int]:
        """Return a snapshot of AdaLN schedule-cache counters and occupancy."""
        stats = getattr(self, "_adaln_cache_stats", None) or {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
        }
        cache = getattr(self, "_adaln_plan_cache", None)
        return {
            "hits": int(stats["hits"]),
            "misses": int(stats["misses"]),
            "evictions": int(stats["evictions"]),
            "entries": len(cache) if cache is not None else 0,
        }

    def _adaln_weight_signature(
        self,
        raw_blocks: list[nn.Module],
        raw_norm_out: nn.Module,
    ) -> Optional[tuple]:
        """Fingerprint every weight tensor read by ``prepare_adaln_plan()``.

        Tracks ``(data_ptr, shape, dtype, device, _version)`` so weight reloads,
        device/dtype casts, LoRA in-place fusion/unfusion, and sleep/wake cycles
        cannot return stale cached AdaLN tables.
        """
        sig: list[tuple] = []
        modules: list[nn.Module] = [self.time_embedder, raw_norm_out.linear]
        for rb in raw_blocks:
            modules.append(rb.adaln_proj.linear)
        for mod in modules:
            for name, param in mod.named_parameters():
                sig.append(
                    (
                        name,
                        int(param.data_ptr()),
                        tuple(param.shape),
                        param.dtype,
                        param.device,
                        _tensor_version(param),
                    )
                )
        return tuple(sig) if sig else None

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

    def prepare_static_context(
        self,
        encoder_hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> MiniMaxH3StaticContext:
        """Project/refine text and build RoPE once for an entire request."""
        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.dtype))
        text_embeds = self.token_refiner(text_embeds)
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
        adaln_map = layout_info.adaln_indices_i32 if layout_info is not None else None
        dedup_plan = timestep_plan
        aliased_steps: list[tuple[torch.Tensor, torch.Tensor, tuple[int, int]]] = []
        if timestep_plan is not None and pre_refiner_opt_enabled():
            rep_by_sig: dict[tuple[int, int | None, int | None, int | None], tuple[int, int]] = {}
            dedup_plan = []
            for unique_ts, ts_idx in timestep_plan:
                step_key = (id(ts_idx), id(unique_ts))
                full_adaln = adaln_map.get(step_key) if adaln_map is not None else None
                sig = (
                    id(ts_idx),
                    _tensor_version(ts_idx),
                    id(full_adaln) if full_adaln is not None else None,
                    _tensor_version(full_adaln) if full_adaln is not None else None,
                )
                rep_key = rep_by_sig.get(sig)
                if rep_key is None:
                    rep_by_sig[sig] = step_key
                    dedup_plan.append((unique_ts, ts_idx))
                else:
                    aliased_steps.append((unique_ts, ts_idx, rep_key))

        plan = build_sharded_step_plan(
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
            timestep_plan=dedup_plan,
            adaln_indices_i32_map=adaln_map,
            modality_num=MINIMAX_H3_MODALITY_NUM,
        )
        if plan is not None and aliased_steps:
            for unique_ts, ts_idx, rep_key in aliased_steps:
                rep_entry = plan.step_indices_local.get(rep_key)
                if rep_entry is not None:
                    _, _, ts_ver, _, adaln_local, ts_local = rep_entry
                    plan.step_indices_local[(id(ts_idx), id(unique_ts))] = (
                        ts_idx,
                        unique_ts,
                        ts_ver,
                        _tensor_version(unique_ts),
                        adaln_local,
                        ts_local,
                    )
        return plan

    def prepare_adaln_plan(
        self,
        unique_timesteps_per_step: list[torch.Tensor],
        *,
        schedule_key: Optional[tuple[tuple[int, ...], ...]] = None,
    ) -> Optional[list[MiniMaxH3StepAdaLN]]:
        """Precompute cross-step ``adaln_proj`` and ``norm_out`` projections once per request.

        Because each step's modulation depends only on the deterministic schedule in
        ``row_timestep_plan`` and frozen model weights (never on prompt embeddings or
        request-specific packed row indices), an exact IEEE-754 float32 schedule +
        weight-version LRU cache safely reuses bit-identical ``MiniMaxH3StepAdaLN``
        tables across requests with matching schedules. Quantized linear layers fall
        back to per-step projection so per-step dynamic quantization scales are unchanged.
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

        batch_adaln = _pre_adaln_batch_enabled()
        batch_norm_out = _pre_norm_out_batch_enabled()
        max_cache_entries = _pre_adaln_cache_max_entries()
        cache_key: Optional[tuple] = None
        if _pre_adaln_cache_enabled() and max_cache_entries > 0 and not torch.is_grad_enabled():
            ts_dtype = unique_timesteps_per_step[0].dtype
            ts_device = unique_timesteps_per_step[0].device
            uniform_ts = ts_dtype == torch.float32 and all(
                ts.dtype == ts_dtype and ts.device == ts_device for ts in unique_timesteps_per_step
            )
            resolved_schedule_key: Optional[tuple[tuple[int, ...], ...]] = None
            if uniform_ts:
                if schedule_key is not None:
                    if (
                        isinstance(schedule_key, tuple)
                        and len(schedule_key) == len(unique_timesteps_per_step)
                        and all(
                            isinstance(step_k, tuple) and len(step_k) == count
                            for step_k, count in zip(schedule_key, counts, strict=True)
                        )
                    ):
                        resolved_schedule_key = schedule_key
                elif ts_device.type == "cpu":
                    resolved_schedule_key = tuple(
                        tuple(
                            int(v)
                            for v in ts.detach().contiguous().reshape(-1).view(torch.int32).tolist()
                        )
                        for ts in unique_timesteps_per_step
                    )
            if resolved_schedule_key is not None:
                weight_sig = self._adaln_weight_signature(raw_blocks, raw_norm_out)
                if weight_sig is not None:
                    time_proj_sig = (
                        int(getattr(self.time_proj, "num_channels", 0)),
                        bool(getattr(self.time_proj, "flip_sin_to_cos", False)),
                        float(getattr(self.time_proj, "downscale_freq_shift", 0.0)),
                        float(getattr(self.time_proj, "scale", 1.0)),
                    )
                    cache_key = (
                        resolved_schedule_key,
                        ts_dtype,
                        ts_device,
                        bool(batch_adaln),
                        bool(batch_norm_out),
                        int(self.config.hidden_size),
                        len(raw_blocks),
                        time_proj_sig,
                        weight_sig,
                    )
                    cache = getattr(self, "_adaln_plan_cache", None)
                    stats = getattr(self, "_adaln_cache_stats", None)
                    if cache is not None and cache_key in cache:
                        cache.move_to_end(cache_key)
                        if stats is not None:
                            stats["hits"] += 1
                        return cache[cache_key]

        all_ts = torch.cat(unique_timesteps_per_step, dim=0)
        all_tproj = self.time_proj(all_ts).to(self.time_embedder.linear_1.weight.dtype)
        if batch_adaln:
            all_temb = self.time_embedder(all_tproj)
            per_step_temb = all_temb.split(counts, dim=0)
        else:
            per_step_tproj = all_tproj.split(counts, dim=0)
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
        if batch_norm_out:
            per_step_norm_out_mod = raw_norm_out.linear(_silu_for(raw_norm_out.linear.dtype)).split(
                counts, dim=0
            )
        else:
            per_step_norm_out_mod = [
                raw_norm_out.linear(silu_step)
                for silu_step in _silu_for(raw_norm_out.linear.dtype).split(counts, dim=0)
            ]

        plan = [
            MiniMaxH3StepAdaLN(
                temb=temb,
                block_mods=block_mods,
                norm_out_mod=nmod,
            )
            for temb, block_mods, nmod in zip(
                per_step_temb,
                zip(*all_block_splits, strict=True),
                per_step_norm_out_mod,
                strict=True,
            )
        ]
        if cache_key is not None:
            cache = getattr(self, "_adaln_plan_cache", None)
            stats = getattr(self, "_adaln_cache_stats", None)
            if cache is not None:
                cache[cache_key] = plan
                cache.move_to_end(cache_key)
                if stats is not None:
                    stats["misses"] += 1
                while len(cache) > max_cache_entries:
                    cache.popitem(last=False)
                    if stats is not None:
                        stats["evictions"] += 1
        return plan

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
        sharded_plan: Optional[H3ShardedStepPlan] = None,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
        """Predict packed velocities using native conditioning and normalized attention time.

        ``conditioning_timesteps`` is the unique H3 time table for AdaLN;
        ``timestep`` is descending noise in [0, 1] for attention/graph scheduling.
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
            packed_hidden_states = sharded_plan.pack_local(video_embeds, audio_embeds)
            if precomputed_adaln is not None:
                temb = precomputed_adaln.temb
            else:
                temb = self.time_proj(conditioning_timesteps)
                temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
            rotary_emb = sharded_plan.rotary_emb_local
            key_padding_mask = sharded_plan.key_padding_mask
            valid_seq_len = sharded_plan.valid_seq_len
            padded_token_tags = sharded_plan.padded_token_tags
            shard_rows_spec = sharded_plan.shard_rows_spec
            shard_rows = (
                sharded_plan.shard_rows
                if (shard_rows_spec or (self.sharder.size > 1 and self.sharder.allow_asymmetric))
                else None
            )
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
            resolved_rows = self.sharder.last_shard_rows(sequence_length)
            shard_rows_spec = (
                format_shard_rows_spec(resolved_rows) if resolved_rows is not None else ""
            )
            shard_rows = (
                resolved_rows
                if resolved_rows is not None
                and (shard_rows_spec or (self.sharder.size > 1 and self.sharder.allow_asymmetric))
                else None
            )

        attention_inputs = {} if vsa_metadata is None else {"vsa_metadata": vsa_metadata}
        if self._uses_deco:
            attention_inputs["token_tags"] = padded_token_tags
        active_group_name: Optional[str] = None
        block_valid_seq_len = valid_seq_len
        use_dynamic_seq_marks = self.sharder.size > 1
        if use_dynamic_seq_marks:
            # Mark all loop-invariant sharded sequence dimensions dynamic on Call #1 so
            # single-warmup disjoint prompt workloads (e.g. bike-repair -> V00/V03/V11/V19,
            # plus any S % align == 0 prompt) compile one symbolic graph per K_ts step pattern
            # (Step 0 K_ts=2 & Step 1..48 K_ts=3, both warmed during req 0) and never stall
            # with cold-shape Dynamo recompiles on subsequent requests.
            _mark_dynamic_dim(adaln_indices, 0)
            _mark_dynamic_dim(rotary_emb[0], 0)
            _mark_dynamic_dim(rotary_emb[1], 0)
            _mark_dynamic_dim(key_padding_mask, -1)
            if self._uses_deco:
                _mark_dynamic_dim(padded_token_tags, 0)
            eff_anchor_valid_seq = valid_seq_len
            if (
                eff_anchor_valid_seq is None
                and key_padding_mask is None
                and self._attn_backend in ("TRTLLM", "VANILLA", "FLASHINFER")
                and self._supports_key_padding_mask
            ):
                eff_anchor_valid_seq = sequence_length
            if eff_anchor_valid_seq is not None and eff_anchor_valid_seq >= 2:
                attention_inputs["valid_seq_anchor"] = _get_valid_seq_anchor(
                    packed_hidden_states.device, int(eff_anchor_valid_seq)
                )
                block_valid_seq_len = None
        if shard_rows is not None:
            # Publish per-rank shard_rows out-of-band and pass total padded sequence length
            # via a dynamic-marked 1D anchor (padded_token_tags) so neither per-rank offsets
            # nor s_total enter static Dynamo guards on Call #1.
            s_total = int(sum(shard_rows))
            if (
                use_dynamic_seq_marks
                and isinstance(padded_token_tags, torch.Tensor)
                and padded_token_tags.ndim == 1
                and padded_token_tags.shape[0] == s_total
                and s_total >= 2
            ):
                _mark_dynamic_dim(padded_token_tags, 0)
                attention_inputs["shard_total_anchor"] = padded_token_tags
            else:
                attention_inputs["shard_total_seq"] = s_total
            if len(self.transformer_blocks) > 0:
                blk0 = getattr(self.transformer_blocks[0], "_orig_mod", self.transformer_blocks[0])
                active_group_name = getattr(getattr(blk0, "attn", None), "attn", None)
                active_group_name = getattr(active_group_name, "group_name", None)
            if not active_group_name:
                active_group_name = self.sharder.group_name
        can_defer = (
            packed_hidden_states.dtype == torch.bfloat16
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
        if (
            packed_hidden_states.is_cuda
            and packed_hidden_states.dtype == torch.bfloat16
            and packed_hidden_states.ndim == 3
            and self.sharder.size > 1
        ):
            register_h3_to_out_tunable_tactic(
                packed_hidden_states.shape[0] * packed_hidden_states.shape[1]
            )
        prev_active_rows = (
            set_active_ulysses_shard_rows(active_group_name, shard_rows)
            if active_group_name is not None and shard_rows is not None
            else None
        )
        try:
            for block, block_mod in zip(self.transformer_blocks, block_mods, strict=True):
                if use_dynamic_seq_marks:
                    # Each of the 50 blocks is compiled individually; re-mark every
                    # sequence-dependent tensor before EVERY block call so both
                    # freshly returned activations and shared step tensors keep
                    # dynamic SymInt marks across blocks 0..49 on Step 0 (K_ts=2)
                    # and Step 1 (K_ts=3) even if Dynamo consumes weak marks per frame.
                    _mark_dynamic_dim(packed_hidden_states, 1)
                    if pending_ff is not None:
                        _mark_dynamic_dim(pending_ff, 1)
                    _mark_dynamic_dim(adaln_indices, 0)
                    _mark_dynamic_dim(rotary_emb[0], 0)
                    _mark_dynamic_dim(rotary_emb[1], 0)
                    _mark_dynamic_dim(key_padding_mask, -1)
                    if "shard_total_anchor" in attention_inputs:
                        _mark_dynamic_dim(attention_inputs["shard_total_anchor"], 0)
                    elif self._uses_deco:
                        _mark_dynamic_dim(padded_token_tags, 0)
                    if "valid_seq_anchor" in attention_inputs:
                        _mark_dynamic_dim(attention_inputs["valid_seq_anchor"], 0)
                block_kwargs = dict(valid_seq_len=block_valid_seq_len, **attention_inputs)
                if block_mod is not None:
                    block_kwargs["precomputed_mod"] = block_mod
                if can_defer:
                    packed_hidden_states, pending_ff, pending_gate = block(
                        packed_hidden_states,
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
                    packed_hidden_states = block(
                        packed_hidden_states,
                        temb,
                        adaln_indices,
                        rotary_emb,
                        key_padding_mask,
                        timestep,
                        **block_kwargs,
                    )
        finally:
            if active_group_name is not None and shard_rows is not None:
                set_active_ulysses_shard_rows(active_group_name, prev_active_rows)

        norm_out_mod = precomputed_adaln.norm_out_mod if precomputed_adaln is not None else None
        if sharded_plan is not None:
            norm_out_dtype = torch.float32 if self._projection_act_dtype == torch.float32 else None
            active_start = 0
            active_end = packed_hidden_states.shape[1]
            sliced_active = False
            if (
                not sharded_plan.full_rank_video_only
                and not sharded_plan.full_rank_audio_only
                and packed_hidden_states.shape[0] == 1
                and (sharded_plan.num_local_video == 0 or sharded_plan.video_pack_contiguous)
                and (sharded_plan.num_local_audio == 0 or sharded_plan.audio_pack_contiguous)
            ):
                starts = []
                ends = []
                if sharded_plan.num_local_video > 0:
                    starts.append(sharded_plan.video_pack_start)
                    ends.append(sharded_plan.video_pack_end)
                if sharded_plan.num_local_audio > 0:
                    starts.append(sharded_plan.audio_pack_start)
                    ends.append(sharded_plan.audio_pack_end)
                if starts:
                    active_start = min(starts)
                    active_end = max(ends)
                    sliced_active = active_start > 0 or active_end < packed_hidden_states.shape[1]
            if sliced_active:
                active_rows = active_end - active_start
                if pending_ff is not None:
                    norm_out_states = self.norm_out(
                        packed_hidden_states,
                        temb,
                        timestep_indices_for_norm,
                        precomputed_mod=norm_out_mod,
                        prev_residual_add=(pending_ff, pending_gate, adaln_indices),
                        output_dtype=norm_out_dtype,
                        row_offset=active_start,
                        out_rows=active_rows,
                    )
                else:
                    norm_out_states = self.norm_out(
                        packed_hidden_states,
                        temb,
                        timestep_indices_for_norm,
                        precomputed_mod=norm_out_mod,
                        output_dtype=norm_out_dtype,
                        row_offset=active_start,
                        out_rows=active_rows,
                    )
                video_hidden = (
                    norm_out_states[
                        :,
                        sharded_plan.video_pack_start - active_start : sharded_plan.video_pack_end
                        - active_start,
                    ]
                    if sharded_plan.num_local_video > 0
                    else None
                )
                audio_hidden = (
                    norm_out_states[
                        :,
                        sharded_plan.audio_pack_start - active_start : sharded_plan.audio_pack_end
                        - active_start,
                    ]
                    if sharded_plan.num_local_audio > 0
                    else None
                )
            else:
                if pending_ff is not None:
                    packed_hidden_states = self.norm_out(
                        packed_hidden_states,
                        temb,
                        timestep_indices_for_norm,
                        precomputed_mod=norm_out_mod,
                        prev_residual_add=(pending_ff, pending_gate, adaln_indices),
                        output_dtype=norm_out_dtype,
                    )
                else:
                    packed_hidden_states = self.norm_out(
                        packed_hidden_states,
                        temb,
                        timestep_indices_for_norm,
                        precomputed_mod=norm_out_mod,
                        output_dtype=norm_out_dtype,
                    )
                video_hidden, audio_hidden = sharded_plan.extract_local_hidden(packed_hidden_states)
            if video_hidden is not None:
                video_output = self.proj_out(
                    video_hidden
                    if video_hidden.dtype == self._projection_act_dtype
                    else video_hidden.to(self._projection_act_dtype)
                )
            else:
                video_output = packed_hidden_states.new_empty(
                    (sharded_plan.batch_size, 0, self.proj_out.out_features),
                    dtype=self._projection_act_dtype,
                )
            if audio_hidden is not None:
                audio_output = self.audio_proj_out(
                    audio_hidden
                    if audio_hidden.dtype == self._projection_act_dtype
                    else audio_hidden.to(self._projection_act_dtype)
                )
            else:
                audio_output = packed_hidden_states.new_empty(
                    (sharded_plan.batch_size, 0, self.audio_proj_out.out_features),
                    dtype=self._projection_act_dtype,
                )
        else:
            norm_out_dtype = (
                torch.float32
                if (
                    self.sharder.size == 1
                    and self._projection_act_dtype == torch.float32
                    and not self.proj_out.has_any_quant
                    and not self.audio_proj_out.has_any_quant
                )
                else None
            )
            if pending_ff is not None:
                packed_hidden_states = self.norm_out(
                    packed_hidden_states,
                    temb,
                    timestep_indices_for_norm,
                    precomputed_mod=norm_out_mod,
                    prev_residual_add=(pending_ff, pending_gate, adaln_indices),
                    output_dtype=norm_out_dtype,
                )
            else:
                packed_hidden_states = self.norm_out(
                    packed_hidden_states,
                    temb,
                    timestep_indices_for_norm,
                    precomputed_mod=norm_out_mod,
                    output_dtype=norm_out_dtype,
                )
            packed_hidden_states = self.sharder.gather(
                packed_hidden_states,
                dim=1,
                unpad_to=sequence_length,
                shard_rows=shard_rows,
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
        self.clear_adaln_cache()
        load_transformer_weights(self, weights)

    def post_load_weights(self) -> None:
        self.clear_adaln_cache()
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
