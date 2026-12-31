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

import contextlib
import weakref
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import AttentionConfig

from .....catalog.attention import KeyPadding
from ...components.attention import MiniMaxH3RotaryPosEmbed
from ...components.attention_adapters import padding_delivery
from ...components.linear import Linear
from ...components.norm import RMSNorm
from ...components.transformer import (
    MiniMaxH3AdaLayerNormModulation,
    MiniMaxH3StaticContext,
    MiniMaxH3StepAdaLN,
    MiniMaxH3TransformerOutput,
    build_adaln_plan_with_budget,
)
from ...components.transformer import (
    MiniMaxH3Transformer3DModel as _StockMiniMaxH3Transformer3DModel,
)
from ...kernels.step_boundary_triton import IS_TRITON_AVAILABLE as _IS_SB_TRITON_AVAILABLE
from ...kernels.step_boundary_triton import h3_fused_proj_in_fp32_to_bf16
from ...ops.vsa import H3VSAMetadata
from ...weights import load_transformer_weights, map_runtime_lora_names
from ..kernels.fused_adaln import h3_adaln_supported
from ..ops.adaln import gate_res_norm_mod as h3_gate_res_norm_mod
from ..ops.adaln import gate_res_norm_mod_ext as h3_gate_res_norm_mod_ext
from ..ops.adaln import gate_res_norm_mod_final as h3_gate_res_norm_mod_final
from ..ops.adaln import norm_mod as h3_norm_mod
from ..ops.ulysses_qkv import (
    begin_u2_wait_telemetry,
    end_u2_wait_telemetry,
    read_u2_lagged_telem_ns,
    reset_u2_wait_telemetry,
)
from .attention import MiniMaxH3Attention, _dense_attention_model_config
from .dense_attention import key_padding
from .mlp import GatedMLP
from .rank_asymmetry import (
    NORM_HEAD_STRIDE,
    OnlineTokenRebalancer,
    default_rebal_deadband_ms_per_block,
    online_rebal_enabled,
    precompile_u2_asym_kernels,
    rebal_signal_mode,
)
from .sequence_sharder import H3SequenceSharder, shard_dit_inputs, shard_refiner_inputs

MINIMAX_H3_MODALITY_NUM = 3


def takes_key_padding_mask(attention_config: AttentionConfig) -> bool:
    return key_padding(attention_config) is not KeyPadding.NONE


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
    sharded_meta_cache: dict[tuple, tuple] = field(default_factory=dict)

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


def _project_and_gather_sharded_segments(
    packed_local: torch.Tensor,
    segments: tuple[tuple[int, int], ...],
    proj: Linear,
    act_dtype: torch.dtype,
    sharder: H3SequenceSharder,
    *,
    token_counts: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Run token-wise ``proj`` on each rank's local slice(s) of ``segments`` before gathering.

    Supports both equal shards and asymmetric per-rank ``token_counts`` (e.g. Ulysses-2 ``(m0, m1)``).
    Projecting locally before communication shrinks the AllGather payload by
    ``hidden_size / out_features`` (~28-56x), halves BF16->FP32 casting and linear compute, and
    preserves exact global row ordering for both T2VA and FL2VA layouts across arbitrary sequence
    lengths and shard splits.
    """
    batch_size, local_m, _ = packed_local.shape
    world_size = sharder.size
    rank = sharder.rank
    group = sharder.group
    assert group is not None

    if token_counts is None:
        counts = (local_m,) * world_size
    else:
        counts = tuple(int(c) for c in token_counts)
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)

    rank_slices: list[list[tuple[int, int]]] = []
    rank_counts: list[int] = []
    for r in range(world_size):
        g_lo = offsets[r]
        g_hi = offsets[r + 1]
        slices_r: list[tuple[int, int]] = []
        count_r = 0
        for seg_lo, seg_hi in segments:
            ov_lo = max(g_lo, seg_lo)
            ov_hi = min(g_hi, seg_hi)
            if ov_lo < ov_hi:
                slices_r.append((ov_lo - g_lo, ov_hi - g_lo))
                count_r += ov_hi - ov_lo
        rank_slices.append(slices_r)
        rank_counts.append(count_r)

    total_rows = sum(rank_counts)
    out_dim = proj.out_features
    out_dtype = proj.weight.dtype
    if total_rows == 0:
        return packed_local.new_empty((batch_size, 0, out_dim), dtype=out_dtype)

    owners = [r for r, cnt in enumerate(rank_counts) if cnt > 0]
    my_slices = rank_slices[rank]
    my_count = rank_counts[rank]

    if my_count > 0:
        if len(my_slices) == 1:
            lo, hi = my_slices[0]
            local_hidden = packed_local[:, lo:hi]
        else:
            local_hidden = torch.cat([packed_local[:, lo:hi] for lo, hi in my_slices], dim=1)
        local_proj = proj(local_hidden.to(act_dtype))
    else:
        local_proj = None

    if len(owners) == 1:
        owner = owners[0]
        if rank == owner:
            assert local_proj is not None
            out = local_proj.contiguous()
        else:
            out = torch.empty(
                (batch_size, total_rows, out_dim),
                dtype=out_dtype,
                device=packed_local.device,
            )
        dist.broadcast(out, src=dist.get_global_rank(group, owner), group=group)
        return out

    max_count = max(rank_counts)
    if my_count == max_count and local_proj is not None:
        send_buf = local_proj.contiguous()
    else:
        send_buf = torch.empty(
            (batch_size, max_count, out_dim),
            dtype=out_dtype,
            device=packed_local.device,
        )
        if my_count > 0 and local_proj is not None:
            send_buf[:, :my_count].copy_(local_proj)

    gathered = torch.empty(
        (world_size, batch_size, max_count, out_dim),
        dtype=out_dtype,
        device=packed_local.device,
    )
    dist.all_gather_into_tensor(gathered, send_buf, group=group)

    if batch_size == 1 and all(cnt == max_count for cnt in rank_counts):
        return gathered.reshape(1, total_rows, out_dim)
    parts = [gathered[r, :, :cnt] for r, cnt in enumerate(rank_counts) if cnt > 0]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def _norm_2d(norm: RMSNorm, hidden_states: torch.Tensor) -> torch.Tensor:
    """Flatten packed rows to select the CTA-per-row RMSNorm kernel."""
    shape = hidden_states.shape
    return norm(hidden_states.reshape(-1, shape[-1])).view(shape)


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
                    out_dtype=out_dtype,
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
                out_dtype=out_dtype,
            )
        shift, scale = mod_out.chunk(2, dim=-1)
        hidden_states = _norm_2d(self.norm, hidden_states)
        out = hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )
        return out.to(out_dtype) if out_dtype is not None and out.dtype != out_dtype else out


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
        use_sm100_ffn_down_cute: bool = False,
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
            use_sm100_ffn_down_cute=use_sm100_ffn_down_cute,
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
        replicate_refiner: bool = False,
        use_sm100_ffn_down_cute: bool = False,
    ) -> None:
        super().__init__()
        refiner_config = model_config
        vgm = model_config.visual_gen_mapping
        tp_size = model_config.mapping.tp_size if model_config.mapping is not None else 1
        if replicate_refiner and vgm is not None and vgm.ulysses_size > 1 and tp_size == 1:
            refiner_config = model_config.model_copy(deep=False)
            refiner_config.visual_gen_mapping = None
        self._local_replicated = refiner_config is not model_config
        self._attn_backend = refiner_config.attention.backend.upper()
        self._supports_key_padding_mask = takes_key_padding_mask(refiner_config.attention)
        self.sharder = H3SequenceSharder(
            refiner_config.visual_gen_mapping,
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
                    model_config=refiner_config,
                    layer_idx=layer_idx,
                    fuse_bf16_gate_up_swiglu=fuse_bf16_gate_up_swiglu,
                    use_sm100_ffn_down_cute=use_sm100_ffn_down_cute,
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

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        hidden_states, key_padding_mask, valid_seq_len = shard_refiner_inputs(
            hidden_states, self.sharder, self._attn_backend, self._supports_key_padding_mask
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
        use_sm100_dit_attn: bool = False,
        enable_u2_ce_fastpaths: bool = False,
        use_sm100_ffn_down_cute: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(
            hidden_size=hidden_size, eps=norm_eps, dtype=model_config.torch_dtype, has_weights=True
        )
        if attention_cls is None:
            attention_cls = trunk_attention_for(model_config)
        attn_init_kwargs: dict[str, object] = {}
        if use_sm100_dit_attn or enable_u2_ce_fastpaths:
            attn_init_kwargs["use_sm100_dit_attn"] = bool(use_sm100_dit_attn)
            attn_init_kwargs["enable_u2_ce_fastpaths"] = bool(enable_u2_ce_fastpaths)
        self.attn = attention_cls(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            qk_norm_eps=qk_norm_eps,
            model_config=model_config,
            layer_idx=layer_idx,
            module_name=f"transformer_blocks.{layer_idx}.attn",
            **attn_init_kwargs,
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
            use_sm100_ffn_down_cute=use_sm100_ffn_down_cute,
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
        u2_m0: Optional[int] = None,
        u2_m1: Optional[int] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._fused_adaln and hidden_states.dtype == torch.bfloat16:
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
                prev_ff_output=prev_ff_output,
                prev_gate_mlp=prev_gate_mlp,
                defer_mlp_residual=defer_mlp_residual,
                u2_m0=u2_m0,
                u2_m1=u2_m1,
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
        if u2_m0 is not None or u2_m1 is not None:
            attn_out = self.attn(
                norm_hidden_states,
                rotary_emb,
                key_padding_mask,
                timestep,
                valid_seq_len,
                vsa_metadata=vsa_metadata,
                token_tags=token_tags,
                u2_m0=u2_m0,
                u2_m1=u2_m1,
            )
        else:
            attn_out = self.attn(
                norm_hidden_states,
                rotary_emb,
                key_padding_mask,
                timestep,
                valid_seq_len,
                vsa_metadata=vsa_metadata,
                token_tags=token_tags,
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
        u2_m0: Optional[int] = None,
        u2_m1: Optional[int] = None,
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
        if u2_m0 is not None or u2_m1 is not None:
            attn_output = self.attn(
                norm_hidden_states,
                rotary_emb,
                key_padding_mask,
                timestep,
                valid_seq_len,
                vsa_metadata=vsa_metadata,
                token_tags=token_tags,
                u2_m0=u2_m0,
                u2_m1=u2_m1,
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


class MiniMaxH3Transformer3DModel(_StockMiniMaxH3Transformer3DModel):
    """MiniMax-H3's packed single-stream joint audio-video transformer.

    Args:
        model_config: VisualGen configuration containing the checkpoint
            architecture, dtype, distributed mapping, and loading settings.
    """

    map_runtime_lora_names = staticmethod(map_runtime_lora_names)
    sharder: H3SequenceSharder

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        *,
        attention_cls: type[MiniMaxH3Attention] | None = None,
        use_sm100_dit_attn: bool = False,
        enable_u2_ce_fastpaths: bool = False,
        enable_u2_online_rebal: bool = False,
        use_sm100_ffn_down_cute: bool = False,
        replicate_refiner: bool = False,
        adaln_plan_mode: str = "stock",
    ) -> None:
        BaseDiffusionModel.__init__(self, model_config)
        self.use_sm100_dit_attn = bool(use_sm100_dit_attn)
        self.enable_u2_ce_fastpaths = bool(enable_u2_ce_fastpaths)
        self.enable_u2_online_rebal = bool(enable_u2_online_rebal)
        self.use_sm100_ffn_down_cute = bool(use_sm100_ffn_down_cute)
        self.replicate_refiner = bool(replicate_refiner)
        self._adaln_plan_mode = self._resolve_adaln_plan_mode(adaln_plan_mode)
        self._attn_backend = getattr(model_config.attention, "backend", "VANILLA")
        padding = key_padding(model_config.attention)
        self._padding_delivery = padding_delivery(model_config.attention)
        self._requires_trailing_padding = padding is KeyPadding.PREFIX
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
        self._u2_asym_configured: bool = False
        self._online_rebal: Optional[OnlineTokenRebalancer] = None
        self._online_rebal_signal_mode: str = "seg_ab"
        self._online_rebal_step: int = 0
        self._online_rebal_seq_len: int = -1
        self._online_rebal_ctx_ref = None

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
            replicate_refiner=self.replicate_refiner,
            use_sm100_ffn_down_cute=self.use_sm100_ffn_down_cute,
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
                    use_sm100_dit_attn=self.use_sm100_dit_attn,
                    enable_u2_ce_fastpaths=self.enable_u2_ce_fastpaths,
                    use_sm100_ffn_down_cute=self.use_sm100_ffn_down_cute,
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
        *,
        step_context: Any = None,
    ) -> MiniMaxH3StaticContext:
        """Project/refine text and build RoPE once for an entire request."""
        del step_context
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
            cpu_minmax_cache: dict[int, tuple[int, int]] = {}
            adaln_i32_cache: dict[int, torch.Tensor] = {}
            for (unique_ts, ts_idx), (cpu_unique_ts, cpu_ts_idx) in zip(
                timestep_plan, cpu_pairs, strict=True
            ):
                if ts_idx.shape != (sequence_length,):
                    raise ValueError(
                        "token_tags and timestep_indices must match the packed sequence length."
                    )
                if cpu_ts_idx.numel():
                    cpu_id = id(cpu_ts_idx)
                    minmax = cpu_minmax_cache.get(cpu_id)
                    if minmax is None:
                        minmax = (int(cpu_ts_idx.min().item()), int(cpu_ts_idx.max().item()))
                        cpu_minmax_cache[cpu_id] = minmax
                    idx_min, idx_max = minmax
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
                    ts_id = id(ts_idx)
                    cached_i32 = adaln_i32_cache.get(ts_id)
                    if cached_i32 is None:
                        cached_i32 = (
                            (ts_idx * MINIMAX_H3_MODALITY_NUM + token_tags_nonneg)
                            .to(torch.int32)
                            .contiguous()
                        )
                        adaln_i32_cache[ts_id] = cached_i32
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

    @staticmethod
    def _resolve_adaln_plan_mode(mode: Optional[str] = None, *, default: str = "stock") -> str:
        raw = mode if mode is not None else default
        norm = str(raw).strip().lower()
        if not norm:
            return default
        valid = ("stock", "bit_exact_time_proj_batch_norm")
        if norm not in valid:
            raise ValueError(f"Unsupported adaln_plan_mode={raw!r}; expected one of {valid}.")
        return norm

    @staticmethod
    def _can_direct_linear(lin) -> bool:
        return (
            not getattr(lin, "has_any_quant", False)
            and getattr(lin, "all_reduce", None) is None
            and not getattr(
                getattr(lin, "strategy", None),
                "use_quack_bf16_gemm",
                getattr(lin, "use_quack_bf16_gemm", False),
            )
            and hasattr(lin, "weight")
        )

    @staticmethod
    def _linear_bias(lin) -> Optional[torch.Tensor]:
        if getattr(lin, "tp_mode", None) == "row" and getattr(lin, "tp_rank", 0) != 0:
            return None
        return getattr(lin, "bias", None)

    @staticmethod
    def record_adaln_plan_stream(
        plan: Optional[list[MiniMaxH3StepAdaLN]],
        stream: torch.cuda.Stream,
    ) -> None:
        """Record ``stream`` as a consumer of all CUDA tensors inside ``plan``."""
        if not plan:
            return
        seen_ptrs: set[int] = set()

        def _mark(tensor: torch.Tensor) -> None:
            if not tensor.is_cuda:
                return
            ptr = int(tensor.untyped_storage().data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                tensor.record_stream(stream)

        for step_plan in plan:
            _mark(step_plan.temb)
            _mark(step_plan.norm_out_mod)
            for bmod in step_plan.block_mods:
                _mark(bmod)

    def _compute_adaln_temb(
        self,
        unique_timesteps_per_step: list[torch.Tensor],
        counts: list[int],
        *,
        all_unique_timesteps: Optional[torch.Tensor],
        resolved_mode: str,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        total_t = sum(counts)
        te_dtype = self.time_embedder.linear_1.weight.dtype
        if resolved_mode == "stock":
            per_step_temb = [
                self.time_embedder(self.time_proj(ts).to(te_dtype))
                for ts in unique_timesteps_per_step
            ]
            return per_step_temb, torch.cat(per_step_temb, dim=0)

        ref_ts = unique_timesteps_per_step[0]
        if (
            all_unique_timesteps is not None
            and int(all_unique_timesteps.shape[0]) == total_t
            and all_unique_timesteps.device == ref_ts.device
            and all_unique_timesteps.dtype == ref_ts.dtype
        ):
            all_unique = all_unique_timesteps
        elif len(unique_timesteps_per_step) == 1:
            all_unique = ref_ts
        else:
            all_unique = torch.cat(unique_timesteps_per_step, dim=0)

        all_tproj = self.time_proj(all_unique).to(te_dtype)
        per_step_tproj = all_tproj.split(counts, dim=0)
        can_fast_temb = (
            getattr(self.time_embedder, "cond_proj", None) is None
            and getattr(self.time_embedder, "post_act", None) is None
            and isinstance(getattr(self.time_embedder, "act", None), nn.SiLU)
            and hasattr(self.time_embedder, "linear_1")
            and hasattr(self.time_embedder, "linear_2")
        )
        if can_fast_temb:
            w1, b1 = self.time_embedder.linear_1.weight, self.time_embedder.linear_1.bias
            w2, b2 = self.time_embedder.linear_2.weight, self.time_embedder.linear_2.bias
            per_step_temb = [
                F.linear(F.silu(F.linear(tp, w1, b1)), w2, b2) for tp in per_step_tproj
            ]
        else:
            per_step_temb = [self.time_embedder(tp) for tp in per_step_tproj]
        return per_step_temb, torch.cat(per_step_temb, dim=0)

    def prepare_adaln_plan(
        self,
        unique_timesteps_per_step: list[torch.Tensor],
        *,
        all_unique_timesteps: Optional[torch.Tensor] = None,
        mode: Optional[str] = None,
        stream: Optional[torch.cuda.Stream] = None,
        precomputed_temb: Optional[tuple[list[torch.Tensor], torch.Tensor]] = None,
    ) -> Optional[list[MiniMaxH3StepAdaLN]]:
        """Batch cross-step ``time_embedder``, ``adaln_proj``, and ``norm_out`` once per request.

        Modes (selected via ``mode`` or instance ``adaln_plan_mode``):
          - ``stock`` (default): stock per-step ``time_proj``/``time_embedder`` and ``norm_out``.
          - ``bit_exact_time_proj_batch_norm``: batched ``time_proj``, bit-exact per-step
            ``time_embedder``, back-to-back ``adaln_proj`` launches, and single batched
            ``norm_out.linear`` GEMM.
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

        def _build() -> list[MiniMaxH3StepAdaLN]:
            return self._build_adaln_plan_impl(
                raw_blocks,
                raw_norm_out,
                unique_timesteps_per_step,
                counts,
                total_t,
                all_unique_timesteps=all_unique_timesteps,
                precomputed_temb=precomputed_temb,
                stream=stream,
                mode=mode,
            )

        return build_adaln_plan_with_budget(
            num_blocks=len(raw_blocks),
            total_timesteps=total_t,
            hidden_size=self.config.hidden_size,
            build_fn=_build,
        )

    def _build_adaln_plan_impl(
        self,
        raw_blocks: list[nn.Module],
        raw_norm_out: nn.Module,
        unique_timesteps_per_step: list[torch.Tensor],
        counts: list[int],
        total_t: int,
        *,
        all_unique_timesteps: Optional[torch.Tensor] = None,
        precomputed_temb: Optional[tuple[list[torch.Tensor], torch.Tensor]] = None,
        stream: Optional[torch.cuda.Stream] = None,
        mode: Optional[str] = None,
    ) -> list[MiniMaxH3StepAdaLN]:
        resolved_mode = self._resolve_adaln_plan_mode(mode, default=self._adaln_plan_mode)
        use_fast_launch = resolved_mode == "bit_exact_time_proj_batch_norm"

        stream_ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        with stream_ctx:
            if precomputed_temb is not None:
                per_step_temb, all_temb = precomputed_temb
            else:
                per_step_temb, all_temb = self._compute_adaln_temb(
                    unique_timesteps_per_step,
                    counts,
                    all_unique_timesteps=all_unique_timesteps,
                    resolved_mode=resolved_mode,
                )

            all_silu_fp32 = F.silu(all_temb)
            silu_by_dtype: dict[torch.dtype, torch.Tensor] = {}

            def _silu_for(dtype: torch.dtype) -> torch.Tensor:
                cached = silu_by_dtype.get(dtype)
                if cached is None:
                    cached = all_silu_fp32.to(dtype)
                    silu_by_dtype[dtype] = cached
                return cached

            mod_cols = 6 * self.config.hidden_size
            num_steps = len(counts)
            norm_lin = raw_norm_out.linear

            if use_fast_launch:
                block_all_mods: list[torch.Tensor] = []
                for raw_block in raw_blocks:
                    lin = raw_block.adaln_proj.linear
                    silu_in = _silu_for(lin.dtype)
                    if self._can_direct_linear(lin):
                        block_all_mods.append(F.linear(silu_in, lin.weight, self._linear_bias(lin)))
                    else:
                        block_all_mods.append(lin(silu_in))

                norm_silu_in = _silu_for(norm_lin.dtype)
                if self._can_direct_linear(norm_lin):
                    all_nmod = F.linear(norm_silu_in, norm_lin.weight, self._linear_bias(norm_lin))
                else:
                    all_nmod = norm_lin(norm_silu_in)
                per_step_nmod = all_nmod.split(counts, dim=0)

                step_block_mods: list[list[torch.Tensor]] = [[] for _ in range(num_steps)]
                for all_mod in block_all_mods:
                    for step_idx, (chunk, n_t) in enumerate(
                        zip(all_mod.split(counts, dim=0), counts, strict=True)
                    ):
                        step_block_mods[step_idx].append(
                            chunk.view(n_t * MINIMAX_H3_MODALITY_NUM, mod_cols)
                        )

                return [
                    MiniMaxH3StepAdaLN(
                        temb=temb,
                        block_mods=tuple(step_block_mods[step_idx]),
                        norm_out_mod=nmod,
                    )
                    for step_idx, (temb, nmod) in enumerate(
                        zip(per_step_temb, per_step_nmod, strict=True)
                    )
                ]

            step_block_mods = [[] for _ in range(num_steps)]
            for raw_block in raw_blocks:
                all_mod = raw_block.adaln_proj.linear(_silu_for(raw_block.adaln_proj.linear.dtype))
                offset = 0
                for step_idx, n_t in enumerate(counts):
                    step_block_mods[step_idx].append(
                        all_mod[offset : offset + n_t].view(n_t * MINIMAX_H3_MODALITY_NUM, mod_cols)
                    )
                    offset += n_t

            plan: list[MiniMaxH3StepAdaLN] = []
            for step_idx, temb in enumerate(per_step_temb):
                nmod = norm_lin(F.silu(temb).to(norm_lin.dtype))
                plan.append(
                    MiniMaxH3StepAdaLN(
                        temb=temb,
                        block_mods=tuple(step_block_mods[step_idx]),
                        norm_out_mod=nmod,
                    )
                )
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
        stack_cache: Any = None,
        *,
        step_context: Any = None,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
        """Predict packed velocities using native conditioning and normalized attention time.

        ``conditioning_timesteps`` is the unique H3 time table for AdaLN;
        ``timestep`` is descending noise in [0, 1] for attention/graph scheduling.
        """
        del attention_kwargs, stack_cache, step_context
        passed_static_context = static_context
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
            static_context = self.prepare_static_context(
                encoder_hidden_states,
                position_ids,
            )

        if static_context.sequence_length != sequence_length:
            raise ValueError("static_context RoPE length must match the packed sequence length.")

        if static_context.text_embeds.shape[1] != text_indices.numel():
            raise ValueError("text_indices must contain one entry for every cached text embedding.")

        is_capturing = (
            not torch.compiler.is_compiling()
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        online_rebal_active = (
            self.enable_u2_online_rebal
            and online_rebal_enabled()
            and self.sharder.size == 2
            and self.sharder.group is not None
            and sequence_length >= 1024
            and hidden_states.is_cuda
            and not is_capturing
        )
        rebal_step = -1
        if online_rebal_active:
            assert self.sharder.group is not None
            # Start a fresh request step counter & telemetry ring whenever static_context
            # or sequence_length changes, while preserving the learned signed thermal level
            # across requests (warmup converges level once; every measured request starts at
            # the steady-state cliff-free split with bit-exact row-independent parity).
            ctx_changed = passed_static_context is not None and (
                self._online_rebal_ctx_ref is None
                or self._online_rebal_ctx_ref() is not passed_static_context
            )
            num_blocks = len(self.transformer_blocks)
            sig_mode = rebal_signal_mode()
            if self._online_rebal is None:
                self._online_rebal_signal_mode = sig_mode
                self._online_rebal = OnlineTokenRebalancer(
                    sequence_length,
                    num_blocks=num_blocks,
                    deadband_ms_per_block=default_rebal_deadband_ms_per_block(sig_mode),
                )
                self._online_rebal_step = 0
                self._online_rebal_seq_len = sequence_length
                self._online_rebal_ctx_ref = (
                    weakref.ref(passed_static_context)
                    if passed_static_context is not None
                    else None
                )
                reset_u2_wait_telemetry(self.sharder.group, hidden_states.device)
            elif self._online_rebal_seq_len != sequence_length or ctx_changed:
                self._online_rebal.reset_for_seq_len(sequence_length, preserve_level=True)
                self._online_rebal_step = 0
                self._online_rebal_seq_len = sequence_length
                self._online_rebal_ctx_ref = (
                    weakref.ref(passed_static_context)
                    if passed_static_context is not None
                    else None
                )
                reset_u2_wait_telemetry(self.sharder.group, hidden_states.device)
            rebal_step = self._online_rebal_step
            lagged_4ch = read_u2_lagged_telem_ns(
                self.sharder.group,
                hidden_states.device,
                rebal_step,
                lag=self._online_rebal.lag_steps,
            )
            if lagged_4ch is not None:
                bar_r0, bar_r1, ws_r0, ws_r1, seg_a_r0, seg_a_r1, seg_b_r0, seg_b_r1 = lagged_4ch
                self._online_rebal.observe_4ch_and_step(
                    step=rebal_step,
                    observed_step=rebal_step - self._online_rebal.lag_steps,
                    bar_r0_ns=bar_r0,
                    bar_r1_ns=bar_r1,
                    ws_r0_ns=ws_r0,
                    ws_r1_ns=ws_r1,
                    seg_a_r0_ns=seg_a_r0,
                    seg_a_r1_ns=seg_a_r1,
                    seg_b_r0_ns=seg_b_r0,
                    seg_b_r1_ns=seg_b_r1,
                    signal_mode=self._online_rebal_signal_mode,
                )
            dyn_m0, dyn_m1 = self._online_rebal.current_split()
            self.sharder.set_dynamic_token_split(sequence_length, dyn_m0, dyn_m1)
            begin_u2_wait_telemetry(
                self.sharder.group,
                hidden_states.device,
                rebal_step,
                sample_wait=self._online_rebal.should_sample_step(rebal_step),
            )
        elif self.sharder.dynamic_token_split is not None:
            self.sharder.clear_dynamic_token_split()

        text_embeds = static_context.text_embeds
        packed_already_sharded = False
        can_direct_pack = (
            layout_info is not None
            and layout_info.pack_kind in ("t2va", "fl2va")
            and hidden_states.shape[1] == layout_info.n_video
            and audio_hidden_states.shape[1] == layout_info.n_audio
            and not getattr(self.proj_in, "has_any_quant", False)
            and not getattr(self.audio_proj_in, "has_any_quant", False)
            and getattr(self.proj_in, "all_reduce", None) is None
            and getattr(self.audio_proj_in, "all_reduce", None) is None
            and not (
                hidden_states.requires_grad
                or audio_hidden_states.requires_grad
                or text_embeds.requires_grad
            )
        )
        if can_direct_pack and layout_info is not None:
            # Build this rank's exact padded shard directly before proj_in / audio_proj_in:
            # - On Ulysses N>1, each rank only projects its own ~S/N rows instead of all S rows.
            # - Writes FP32 projections directly into BF16 packed_local via .copy_() (eliminating
            #   intermediate BF16 video_embeds AND the full-sequence CatArrayBatchedCopy kernel).
            token_counts_plan, pad_plan = self.sharder.plan_dit_split(sequence_length)
            if self.sharder.size > 1:
                g_lo = sum(token_counts_plan[: self.sharder.rank])
                local_m = token_counts_plan[self.sharder.rank]
                g_hi = g_lo + local_m
                packed_already_sharded = True
            else:
                g_lo = 0
                local_m = sequence_length + pad_plan
                g_hi = local_m
                packed_already_sharded = True

            if layout_info.pack_kind == "t2va":
                segments = [
                    ("text", 0, layout_info.n_text, 0),
                    ("audio", layout_info.n_text, layout_info.n_text + layout_info.n_audio, 0),
                    ("video", layout_info.n_text + layout_info.n_audio, sequence_length, 0),
                ]
            else:
                c = layout_info.n_cond_video
                n_ta = layout_info.n_text + c
                n_taa = n_ta + layout_info.n_audio
                segments = [
                    ("text", 0, layout_info.n_text, 0),
                    ("video", layout_info.n_text, n_ta, 0),
                    ("audio", n_ta, n_taa, 0),
                    ("video", n_taa, sequence_length, c),
                ]
            if pad_plan > 0:
                segments.append(("pad", sequence_length, sequence_length + pad_plan, 0))

            overlaps: list[tuple[str, int, int, int, int]] = []
            for kind, seg_lo, seg_hi, src_base in segments:
                ov_lo = max(g_lo, seg_lo)
                ov_hi = min(g_hi, seg_hi)
                if ov_lo < ov_hi:
                    overlaps.append(
                        (
                            kind,
                            ov_lo - g_lo,
                            ov_hi - g_lo,
                            src_base + (ov_lo - seg_lo),
                            src_base + (ov_hi - seg_lo),
                        )
                    )

            batch_size = text_embeds.shape[0]
            if (
                len(overlaps) == 1
                and overlaps[0][0] == "video"
                and overlaps[0][1] == 0
                and overlaps[0][2] == local_m
            ):
                # Pure-video rank fast path (e.g. Rank 1 on unpadded T2VA):
                # 1 half-size proj_in GEMM + 1 half-size cast, zero audio_proj_in, zero cat/copy.
                _, _, _, src_lo, src_hi = overlaps[0]
                v_slice = hidden_states[:, src_lo:src_hi]
                if batch_size > 1 and not v_slice.is_contiguous():
                    v_slice = v_slice.contiguous()
                if v_slice.dtype != self._projection_act_dtype:
                    v_slice = v_slice.to(self._projection_act_dtype)
                packed_hidden_states = self.proj_in(v_slice).to(text_embeds.dtype)
            else:
                packed_hidden_states = text_embeds.new_empty(
                    (batch_size, local_m, text_embeds.shape[-1])
                )
                for kind, dst_lo, dst_hi, src_lo, src_hi in overlaps:
                    if kind == "text":
                        packed_hidden_states[:, dst_lo:dst_hi].copy_(text_embeds[:, src_lo:src_hi])
                    elif kind == "audio":
                        a_slice = audio_hidden_states[:, src_lo:src_hi]
                        if batch_size > 1 and not a_slice.is_contiguous():
                            a_slice = a_slice.contiguous()
                        if a_slice.dtype != self._projection_act_dtype:
                            a_slice = a_slice.to(self._projection_act_dtype)
                        dst_slice = packed_hidden_states[:, dst_lo:dst_hi]
                        if (
                            _IS_SB_TRITON_AVAILABLE
                            and not torch.is_grad_enabled()
                            and dst_slice.dtype == torch.bfloat16
                            and isinstance(self.audio_proj_in, Linear)
                            and not self.audio_proj_in.has_any_quant
                            and self.audio_proj_in.weight is not None
                            and self.audio_proj_in.weight.is_cuda
                            and self.audio_proj_in.weight.dtype == torch.float32
                            and a_slice.is_cuda
                            and a_slice.dtype == torch.float32
                        ):
                            h3_fused_proj_in_fp32_to_bf16(
                                a_slice,
                                self.audio_proj_in.weight,
                                self.audio_proj_in.bias,
                                dst_slice,
                            )
                        else:
                            dst_slice.copy_(self.audio_proj_in(a_slice))
                    elif kind == "video":
                        v_slice = hidden_states[:, src_lo:src_hi]
                        if batch_size > 1 and not v_slice.is_contiguous():
                            v_slice = v_slice.contiguous()
                        if v_slice.dtype != self._projection_act_dtype:
                            v_slice = v_slice.to(self._projection_act_dtype)
                        dst_slice = packed_hidden_states[:, dst_lo:dst_hi]
                        if (
                            _IS_SB_TRITON_AVAILABLE
                            and not torch.is_grad_enabled()
                            and dst_slice.dtype == torch.bfloat16
                            and isinstance(self.proj_in, Linear)
                            and not self.proj_in.has_any_quant
                            and self.proj_in.weight is not None
                            and self.proj_in.weight.is_cuda
                            and self.proj_in.weight.dtype == torch.float32
                            and v_slice.is_cuda
                            and v_slice.dtype == torch.float32
                        ):
                            h3_fused_proj_in_fp32_to_bf16(
                                v_slice, self.proj_in.weight, self.proj_in.bias, dst_slice
                            )
                        else:
                            dst_slice.copy_(self.proj_in(v_slice))
                    else:
                        packed_hidden_states[:, dst_lo:dst_hi].zero_()
        else:
            video_embeds = self.proj_in(hidden_states.to(self._projection_act_dtype))
            audio_embeds = self.audio_proj_in(audio_hidden_states.to(self._projection_act_dtype))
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
        sharded_meta_key = None
        cached_meta = None
        if packed_already_sharded and layout_info is not None and cached_adaln_i32 is not None:
            plan_counts, _ = self.sharder.plan_dit_split(sequence_length)
            sharded_meta_key = (
                self.sharder.size,
                self.sharder.rank,
                plan_counts,
                self._attn_backend,
                self._supports_key_padding_mask,
                self._requires_trailing_padding,
                text_embeds.shape[0],
                id(rotary_emb[0]),
                id(rotary_emb[1]),
                id(adaln_indices),
                id(timestep_indices),
            )
            cached_meta = layout_info.sharded_meta_cache.get(sharded_meta_key)

        if cached_meta is not None:
            (
                adaln_indices,
                timestep_indices_for_norm,
                rotary_emb,
                key_padding_mask,
                valid_seq_len,
                padded_token_tags,
                token_counts,
            ) = cached_meta
        else:
            need_token_counts = bool(
                online_rebal_active
                or self.enable_u2_online_rebal
                or self.sharder.dynamic_token_split is not None
            )
            shard_out = shard_dit_inputs(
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
                packed_already_sharded=packed_already_sharded,
                return_token_counts=need_token_counts,
            )
            if need_token_counts:
                (
                    packed_hidden_states,
                    adaln_indices,
                    timestep_indices_for_norm,
                    rotary_emb,
                    key_padding_mask,
                    valid_seq_len,
                    padded_token_tags,
                    token_counts,
                ) = shard_out
            else:
                (
                    packed_hidden_states,
                    adaln_indices,
                    timestep_indices_for_norm,
                    rotary_emb,
                    key_padding_mask,
                    valid_seq_len,
                    padded_token_tags,
                ) = shard_out
                token_counts = (packed_hidden_states.shape[1],) * self.sharder.size
            if sharded_meta_key is not None and layout_info is not None:
                layout_info.sharded_meta_cache[sharded_meta_key] = (
                    adaln_indices,
                    timestep_indices_for_norm,
                    rotary_emb,
                    key_padding_mask,
                    valid_seq_len,
                    padded_token_tags,
                    token_counts,
                )

        attention_inputs: dict[str, object] = (
            {} if vsa_metadata is None else {"vsa_metadata": vsa_metadata}
        )
        if self._uses_deco:
            attention_inputs["token_tags"] = padded_token_tags
        u2_tokens_active = (
            self.sharder.size == 2
            and len(token_counts) == 2
            and (
                token_counts[0] != token_counts[1]
                or online_rebal_active
                or (self.enable_u2_ce_fastpaths and sequence_length >= 1024 and not is_capturing)
            )
        )
        if online_rebal_active:
            # Keep local shard length symbolic under torch.compile so dynamic (m0, m1) never recompiles.
            torch._dynamo.maybe_mark_dynamic(packed_hidden_states, 1)
            torch._dynamo.maybe_mark_dynamic(adaln_indices, 0)
            if isinstance(rotary_emb, tuple) and len(rotary_emb) == 2:
                torch._dynamo.maybe_mark_dynamic(rotary_emb[0], 0)
                torch._dynamo.maybe_mark_dynamic(rotary_emb[1], 0)
        if u2_tokens_active:
            attention_inputs["u2_m0"] = token_counts[0]
            attention_inputs["u2_m1"] = token_counts[1]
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
        for block, block_mod in zip(self.transformer_blocks, block_mods, strict=True):
            if online_rebal_active:
                # Re-mark block-to-block eager outputs so every individually compiled block
                # (blocks 0..49) traces dim-1 as symbolic from Step 0 (zero Step-2 recompile).
                torch._dynamo.maybe_mark_dynamic(packed_hidden_states, 1)
                if pending_ff is not None:
                    torch._dynamo.maybe_mark_dynamic(pending_ff, 1)
            block_kwargs = dict(valid_seq_len=valid_seq_len, **attention_inputs)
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

        if online_rebal_active and self.sharder.group is not None:
            end_u2_wait_telemetry(self.sharder.group, hidden_states.device, rebal_step)
            self._online_rebal_step += 1

        can_project_before_gather = (
            self.sharder.size > 1
            and self.sharder.group is not None
            and not self.proj_out.has_any_quant
            and not self.audio_proj_out.has_any_quant
            and self.proj_out.all_reduce is None
            and self.audio_proj_out.all_reduce is None
            and layout_info is not None
            and layout_info.pack_kind in ("t2va", "fl2va")
            and sum(token_counts) >= sequence_length
        )
        # Emit bit-exact BF16-rounded FP32 directly from final AdaLN whenever proj_out consumes
        # FP32 locally without an intervening full-hidden-size AllGather (eliminates 48 BF16->FP32
        # cast kernels per request without increasing NCCL traffic).
        final_out_dtype = (
            torch.float32
            if (
                self._projection_act_dtype == torch.float32
                and (can_project_before_gather or self.sharder.size == 1)
            )
            else None
        )
        norm_out_mod = precomputed_adaln.norm_out_mod if precomputed_adaln is not None else None
        if pending_ff is not None:
            packed_hidden_states = self.norm_out(
                packed_hidden_states,
                temb,
                timestep_indices_for_norm,
                precomputed_mod=norm_out_mod,
                prev_residual_add=(pending_ff, pending_gate, adaln_indices),
                out_dtype=final_out_dtype,
            )
        else:
            packed_hidden_states = self.norm_out(
                packed_hidden_states,
                temb,
                timestep_indices_for_norm,
                precomputed_mod=norm_out_mod,
                out_dtype=final_out_dtype,
            )
        if can_project_before_gather:
            assert layout_info is not None
            if layout_info.pack_kind == "t2va":
                a_start = layout_info.n_text
                v_start = a_start + layout_info.n_audio
                video_segments = ((v_start, sequence_length),)
                audio_segments = ((a_start, v_start),)
            else:
                t_end = layout_info.n_text
                a_start = t_end + layout_info.n_cond_video
                a_end = a_start + layout_info.n_audio
                video_segments = ((t_end, a_start), (a_end, sequence_length))
                audio_segments = ((a_start, a_end),)
            video_output = _project_and_gather_sharded_segments(
                packed_hidden_states,
                video_segments,
                self.proj_out,
                self._projection_act_dtype,
                self.sharder,
                token_counts=token_counts,
            )
            audio_output = _project_and_gather_sharded_segments(
                packed_hidden_states,
                audio_segments,
                self.audio_proj_out,
                self._projection_act_dtype,
                self.sharder,
                token_counts=token_counts,
            )
        else:
            packed_hidden_states = self.sharder.gather(
                packed_hidden_states,
                dim=1,
                unpad_to=sequence_length,
                token_counts=token_counts,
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

    def reset_online_rebalancer(self) -> None:
        """Reset per-request closed-loop token rebalancing state back to symmetric ``level=0``."""
        self._online_rebal = None
        self._online_rebal_step = 0
        self._online_rebal_seq_len = -1
        self._online_rebal_ctx_ref = None
        self.sharder.clear_dynamic_token_split()

    def configure_u2_asymmetry(
        self,
        *,
        device: Optional[torch.device] = None,
        precompile: bool = True,
        warmup_seq_len: int = 37757,
        force: bool = False,
    ) -> None:
        """Precompile SM100 Ulysses-2 kernels and prewarm telemetry once at startup."""
        if self.sharder.size != 2 or self.sharder.group is None:
            return
        if not (
            self.use_sm100_dit_attn or self.enable_u2_ce_fastpaths or self.enable_u2_online_rebal
        ):
            return
        if self._u2_asym_configured and not force:
            return
        if device is None:
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device("cuda", torch.cuda.current_device())
        if device.type != "cuda" and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        elif device.type == "cuda" and device.index is None and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        self._u2_asym_configured = True
        local_h = self.config.num_attention_heads // 2
        if precompile and device.type == "cuda":
            precompile_u2_asym_kernels(
                device,
                self.sharder.rank,
                (local_h,),
                seq_len=warmup_seq_len,
            )
            sfu_needed_heads: set[int] = set()
            hybrid_needed_heads: set[int] = set()
            for block in self.transformer_blocks:
                orig = getattr(block, "_orig_mod", block)
                attn = getattr(orig, "attn", None)
                if attn is not None and hasattr(attn, "refresh_qk_norm_policy"):
                    attn.refresh_qk_norm_policy()
                    mode = getattr(attn, "tail_attn_mode", "incumbent")
                    if mode == "online_sfu":
                        sfu_needed_heads.add(local_h)
                    elif mode == "hybrid":
                        hybrid_needed_heads.add(local_h)
            if sfu_needed_heads or hybrid_needed_heads:
                from ..kernels.dit_attn_online_sfu_cute import dit_attn_online_sfu_available
                from ..kernels.dit_attn_online_sfu_cute import (
                    precompile_hybrid_poly_sfu as precompile_dit_attn_hybrid_poly_sfu,
                )
                from ..kernels.dit_attn_online_sfu_cute import (
                    precompile_online_sfu as precompile_dit_attn_online_sfu,
                )

                if dit_attn_online_sfu_available():
                    for h_cnt in sorted(sfu_needed_heads):
                        precompile_dit_attn_online_sfu(device, heads=h_cnt)
                    for h_cnt in sorted(hybrid_needed_heads):
                        precompile_dit_attn_hybrid_poly_sfu(
                            device,
                            heads=h_cnt,
                            qk_max_cols=NORM_HEAD_STRIDE,
                        )
            if self.enable_u2_online_rebal and online_rebal_enabled():
                from ..ops.ulysses_qkv import prewarm_u2_wait_telemetry

                prewarm_u2_wait_telemetry(self.sharder.group, device, seq_len=warmup_seq_len)
