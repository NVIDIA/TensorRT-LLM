# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 SM100 BF16 Ulysses-8 transformer with U8 CuTe-DSL blocks and sharded-step forward."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig

from ..components.attention_adapters.runtime import H3AttentionRuntime
from ..components.mlp import GatedMLP
from ..components.transformer import (
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3AdaLayerNormOut,
    MiniMaxH3StaticContext,
    MiniMaxH3StepAdaLN,
    MiniMaxH3Transformer3DModel,
    MiniMaxH3TransformerBlock,
    MiniMaxH3TransformerOutput,
    _supports_xblk_adaln,
)
from ..ops.adaln_u8 import (
    h3_u8_final_norm_mod,
    h3_u8_gate_res_norm_mod,
    h3_u8_gate_res_norm_mod_ext,
    h3_u8_norm_mod,
)
from ..ops.ffn_swiglu_u8 import h3_u8_gate_up_swiglu
from ..ops.linear import register_h3_to_out_tunable_tactic
from ..ops.vsa import H3VSAMetadata
from .attention import H3U8Attention
from .linear import install_u8_linear_strategy
from .sequence_sharder import H3ShardedStepPlan, H3U8SequenceSharder, build_sharded_step_plan


class H3U8GatedMLP(GatedMLP):
    """Ulysses-8 FFN pairing ``h3_u8_gate_up_swiglu`` with ``H3U8Bf16LinearStrategy`` down_proj."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        install_u8_linear_strategy(self.down_proj)
        self.fuse_bf16_gate_up_swiglu = bool(
            kwargs.get("fuse_bf16_gate_up_swiglu", False) and h3_u8_gate_up_swiglu.available()
        )
        self._fuse_gate_up_swiglu_static = (
            self.fuse_bf16_gate_up_swiglu
            and h3_u8_gate_up_swiglu.supports_projection(self.gate_up_proj)
        )

    def _can_fuse_gate_up_swiglu_bf16(self, x: torch.Tensor) -> bool:
        return h3_u8_gate_up_swiglu.can_use(
            enabled=self._fuse_gate_up_swiglu_static and self.fuse_bf16_gate_up_swiglu,
            weight=self.gate_up_proj.weight,
            x=x,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._can_fuse_gate_up_swiglu_bf16(x):
            h = h3_u8_gate_up_swiglu(x.reshape(-1, x.shape[-1]), self.gate_up_proj.weight)
            return self.down_proj(h.reshape(*x.shape[:-1], h.shape[-1]))
        return super().forward(x)


class H3U8AdaLayerNormOut(MiniMaxH3AdaLayerNormOut):
    """Final per-timestep shift/scale RMSNorm dispatching to U8 SM100 CuTe-DSL AdaLN."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        timestep_indices: torch.Tensor,
        precomputed_mod: Optional[torch.Tensor] = None,
        prev_residual_add: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if (
            self._fused_adaln
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and self.norm.weight.dtype == torch.bfloat16
            and not hidden_states.requires_grad
            and prev_residual_add is None
        ):
            mod = (
                precomputed_mod
                if precomputed_mod is not None
                else self.linear(F.silu(temb).to(self.linear.dtype))
            )
            return h3_u8_final_norm_mod(
                hidden_states,
                self.norm.weight,
                mod,
                timestep_indices,
                self.norm.variance_epsilon,
                1,
                0,
            )
        return super().forward(
            hidden_states,
            temb,
            timestep_indices,
            precomputed_mod=precomputed_mod,
            prev_residual_add=prev_residual_add,
        )


class H3U8TransformerBlock(MiniMaxH3TransformerBlock):
    """MiniMax-H3 block specialized for SM100 BF16 Ulysses-8 (zero-copy NHD + U8 AdaLN/FFN)."""

    def __init__(self, **kwargs) -> None:
        kwargs["attention_cls"] = H3U8Attention
        super().__init__(**kwargs)
        self.ff = H3U8GatedMLP(
            hidden_size=kwargs["hidden_size"],
            intermediate_size=kwargs["ffn_dim"],
            bias=False,
            dtype=kwargs["model_config"].torch_dtype,
            config=kwargs["model_config"],
            reduce_output=kwargs["model_config"].mapping.tp_size > 1,
            layer_idx=kwargs["layer_idx"],
            fuse_bf16_gate_up_swiglu=kwargs.get("fuse_bf16_gate_up_swiglu", False),
        )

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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_size = hidden_states.shape[-1]
        mod = precomputed_mod if precomputed_mod is not None else self.adaln_proj.table(temb)
        if prev_ff_output is not None:
            if prev_gate_mlp is None:
                raise ValueError("prev_gate_mlp is required when prev_ff_output is provided.")
            hidden_states, norm_hidden_states = h3_u8_gate_res_norm_mod_ext(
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
            norm_hidden_states = h3_u8_norm_mod(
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
        hidden_states, norm_hidden_states = h3_u8_gate_res_norm_mod(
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


class H3U8Transformer3DModel(MiniMaxH3Transformer3DModel):
    """MiniMax-H3 SM100 BF16 Ulysses-8 transformer supporting sharded inter-step execution."""

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        *,
        attention_runtime: H3AttentionRuntime | None = None,
    ) -> None:
        super().__init__(
            model_config,
            attention_cls=H3U8Attention,
            attention_runtime=attention_runtime,
        )
        cfg = self.config
        self.sharder = H3U8SequenceSharder(
            model_config.visual_gen_mapping,
            num_attention_heads=cfg.num_attention_heads,
        )
        fuse_bf16_gate_up_swiglu = model_config.quant_config.quant_algo is None
        self.transformer_blocks = nn.ModuleList(
            [
                H3U8TransformerBlock(
                    hidden_size=cfg.hidden_size,
                    num_attention_heads=cfg.num_attention_heads,
                    attention_head_dim=cfg.attention_head_dim,
                    ffn_dim=cfg.ffn_dim,
                    time_embed_dim=cfg.time_embed_dim,
                    attention_cls=H3U8Attention,
                    norm_eps=cfg.norm_eps,
                    qk_norm_eps=cfg.qk_norm_eps,
                    model_config=model_config,
                    layer_idx=layer_idx,
                    fuse_bf16_gate_up_swiglu=fuse_bf16_gate_up_swiglu,
                    attention_runtime=self.attention_runtime,
                )
                for layer_idx in range(cfg.num_layers)
            ]
        )
        self.norm_out = H3U8AdaLayerNormOut(
            cfg.hidden_size,
            cfg.time_embed_dim,
            cfg.final_norm_eps,
            model_config,
        )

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
        """Build a sequence-sharded inter-step plan for Ulysses-8 ranks."""
        if self.sharder.size <= 1:
            return None
        if any(
            module.has_any_quant
            for module in (self.proj_in, self.audio_proj_in, self.proj_out, self.audio_proj_out)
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
        return_dict: bool = True,
        static_context: Optional[MiniMaxH3StaticContext] = None,
        vsa_metadata: H3VSAMetadata | None = None,
        precomputed_adaln: Optional[MiniMaxH3StepAdaLN] = None,
        sharded_plan: Optional[H3ShardedStepPlan] = None,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
        if sharded_plan is None:
            return super().forward(
                hidden_states=hidden_states,
                audio_hidden_states=audio_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timestep,
                conditioning_timesteps=conditioning_timesteps,
                timestep_indices=timestep_indices,
                token_tags=token_tags,
                position_ids=position_ids,
                video_indices=video_indices,
                audio_indices=audio_indices,
                text_indices=text_indices,
                return_dict=return_dict,
                static_context=static_context,
                vsa_metadata=vsa_metadata,
                precomputed_adaln=precomputed_adaln,
            )

        proj_dtype = self._projection_act_dtype
        local_video_embeds = (
            self.proj_in(hidden_states.to(proj_dtype)) if hidden_states.shape[1] > 0 else None
        )
        local_audio_embeds = (
            self.audio_proj_in(audio_hidden_states.to(proj_dtype))
            if audio_hidden_states.shape[1] > 0
            else None
        )
        packed_hidden_states = sharded_plan.pack_local_hidden(
            local_video_embeds, local_audio_embeds
        )
        adaln_indices, timestep_indices_for_norm = sharded_plan.get_local_step_indices(
            timestep_indices, conditioning_timesteps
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

        attention_inputs = {} if vsa_metadata is None else {"vsa_metadata": vsa_metadata}
        if self._takes_token_tags:
            attention_inputs["token_tags"] = padded_token_tags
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
        for block, block_mod in zip(self.transformer_blocks, block_mods, strict=True):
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

        norm_out_mod = precomputed_adaln.norm_out_mod if precomputed_adaln is not None else None
        if pending_ff is not None:
            packed_hidden_states = self.norm_out(
                packed_hidden_states,
                temb,
                timestep_indices_for_norm,
                precomputed_mod=norm_out_mod,
                prev_residual_add=(pending_ff, pending_gate, adaln_indices),
            )
        else:
            packed_hidden_states = self.norm_out(
                packed_hidden_states,
                temb,
                timestep_indices_for_norm,
                precomputed_mod=norm_out_mod,
            )
        video_hidden, audio_hidden = sharded_plan.extract_local_hidden(packed_hidden_states)
        if video_hidden is not None:
            video_output = self.proj_out(video_hidden.to(proj_dtype))
        else:
            video_output = packed_hidden_states.new_empty(
                (sharded_plan.batch_size, 0, self.proj_out.out_features),
                dtype=proj_dtype,
            )
        if audio_hidden is not None:
            audio_output = self.audio_proj_out(audio_hidden.to(proj_dtype))
        else:
            audio_output = packed_hidden_states.new_empty(
                (sharded_plan.batch_size, 0, self.audio_proj_out.out_features),
                dtype=proj_dtype,
            )

        if not return_dict:
            return video_output, audio_output
        return MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)
