# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero-copy NHD P2P + FlashInfer SM100 CuTe-DSL attention for the SM100 BF16 Ulysses-8 target."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig

from ..components.attention import MiniMaxH3Attention
from ..components.attention_adapters import filter_adapter_inputs
from ..components.attention_adapters.runtime import H3AttentionRuntime
from ..components.ulysses_attention import H3UlyssesAttention
from ..ops.sdpa import cleanup_flashinfer_cute_sdpa_caches, h3_flashinfer_cute_dsl_sdpa
from ..ops.ulysses_p2p import (
    cleanup_ulysses_p2p_workspaces,
    h3_qkv_qk_norm_rope_p2p,
    h3_ulysses_p2p_out,
    h3_ulysses_p2p_qkv,
    register_ulysses_p2p_group,
)
from .linear import install_u8_linear_strategy


class H3U8AttentionResource:
    """Pipeline-owned resource registered on ``H3AttentionRuntime`` for U8 P2P & SDPA caches."""

    def __init__(self) -> None:
        self.group_names: set[str] = set()

    def register_group(self, group_name: str, group: dist.ProcessGroup) -> None:
        register_ulysses_p2p_group(group_name, group)
        self.group_names.add(group_name)

    def cleanup(self) -> None:
        for name in list(self.group_names):
            cleanup_ulysses_p2p_workspaces(name)
        cleanup_flashinfer_cute_sdpa_caches()


class H3U8Attention(MiniMaxH3Attention):
    """MiniMax-H3 SM100 BF16 Ulysses-8 attention with direct NVLink P2P and zero-copy NHD SDPA.

    Replaces ``QKV -> all_to_all -> BHSD SDPA -> all_to_all`` with:
    ``qkv_qk_rope_p2p_cute`` -> ``FlashInfer SM100 CuTe-DSL NHD`` (unpadded) ->
    ``ulysses_p2p_scatter`` -> ``to_out`` (cuBLASLt / pinned TunableOp).
    """

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        *,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm_eps: float,
        layer_idx: int,
        module_name: str,
        attention_runtime: H3AttentionRuntime | None = None,
    ) -> None:
        runtime = attention_runtime if attention_runtime is not None else H3AttentionRuntime()
        super().__init__(
            model_config,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            qk_norm_eps=qk_norm_eps,
            layer_idx=layer_idx,
            module_name=module_name,
            attention_runtime=runtime,
        )
        install_u8_linear_strategy(self.to_out[0])
        self._u8_runtime = runtime
        self._u8_resource = runtime.get_resource(H3U8AttentionResource)
        self._scale = 1.0 / math.sqrt(attention_head_dim)
        self._attention_backend = model_config.attention.backend
        self._attention_recipe = getattr(model_config.attention, "quant_attention_config", None)
        self._u8_group_name: str | None = None
        self._u8_world_size = 1
        self._u8_inner_heads_first = False
        if isinstance(self.attn, H3UlyssesAttention):
            self._u8_world_size = self.attn.size
            self._u8_inner_heads_first = self.attn.inner_heads_first
            group_name = getattr(self.attn.group, "group_name", None)
            if self._u8_world_size > 1 and isinstance(group_name, str) and group_name:
                self._u8_group_name = group_name
                self._u8_resource.register_group(group_name, self.attn.group)

        # Unquantized FLASHINFER uses zero-copy NHD layout [B, S, H, D] directly.
        self._use_nhd_flashinfer = (
            self._attention_backend == "FLASHINFER" and self._attention_recipe is None
        )
        self._p2p_heads_first = False if self._use_nhd_flashinfer else self._u8_inner_heads_first
        inner = getattr(self.attn, "inner", self.attn)
        vgm = model_config.visual_gen_mapping
        u = vgm.ulysses_size if vgm is not None else 1
        tp = model_config.mapping.tp_size
        self._ulysses_fused_qkv_p2p = (
            not self.use_async_ulysses
            and self.fuse_qk_norm_rope
            and isinstance(self.attn, H3UlyssesAttention)
            and h3_qkv_qk_norm_rope_p2p.supports_module(
                qkv_proj=self.qkv_proj,
                norm_q=self.norm_q,
                norm_k=self.norm_k,
                local_num_heads=self.local_num_attention_heads,
                local_num_kv_heads=self.local_num_key_value_heads,
                head_dim=self.head_dim,
                ulysses_size=u,
                tp_size=tp,
                group_name=self._u8_group_name,
                inner_heads_first=self._p2p_heads_first,
                inner_supports_fused_qkv=inner.support_fused_qkv(),
                has_forward_from_qkv=True,
            )
        )

    def _run_nhd_flashinfer(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: Optional[torch.Tensor],
        valid_seq_len: Optional[int],
    ) -> torch.Tensor:
        if key_padding_mask is not None:
            mask = key_padding_mask[:, None, None, :]
            return F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=mask,
                scale=self._scale,
            ).transpose(1, 2)
        if valid_seq_len is not None:
            seq_len = q.shape[1]
            if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq_len:
                raise ValueError("valid_seq_len must be a host integer in [0, sequence length].")
            if valid_seq_len == 0:
                return q.new_empty((q.shape[0], 0, q.shape[2], q.shape[3]))
            if valid_seq_len < seq_len:
                qt, kt, vt = (
                    q[:, :valid_seq_len, :, :],
                    k[:, :valid_seq_len, :, :],
                    v[:, :valid_seq_len, :, :],
                )
                if h3_flashinfer_cute_dsl_sdpa.can_use(qt, kt, vt):
                    return h3_flashinfer_cute_dsl_sdpa(qt, kt, vt, self._scale)
                return F.scaled_dot_product_attention(
                    qt.transpose(1, 2),
                    kt.transpose(1, 2),
                    vt.transpose(1, 2),
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self._scale,
                ).transpose(1, 2)
        if h3_flashinfer_cute_dsl_sdpa.can_use(q, k, v):
            return h3_flashinfer_cute_dsl_sdpa(q, k, v, self._scale)
        return F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=self._scale,
        ).transpose(1, 2)

    def _run_from_exchanged_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        batch: int,
        local_rows: int,
        key_padding_mask: Optional[torch.Tensor],
        valid_seq_len: Optional[int],
        timestep: Optional[torch.Tensor],
        token_tags: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert isinstance(self.attn, H3UlyssesAttention)
        seq = local_rows * self._u8_world_size
        if self._use_nhd_flashinfer:
            out = self._run_nhd_flashinfer(
                q, k, v, key_padding_mask=key_padding_mask, valid_seq_len=valid_seq_len
            )
            heads_first = False
        else:
            kwargs: dict[str, Any] = {
                "key_padding_mask": key_padding_mask,
                "discard_padded_queries": True,
                "valid_seq_len": valid_seq_len,
                "timestep": timestep,
                "token_tags": token_tags,
            }
            filtered = filter_adapter_inputs(self.attn.inner, kwargs)
            out = self.attn.inner.forward(
                q=q, k=k, v=v, batch_size=batch, seq_len=seq, seq_len_kv=seq, **filtered
            )
            heads_first = self._u8_inner_heads_first

        if h3_ulysses_p2p_out.can_use(
            out, group_name=self._u8_group_name, world_size=self._u8_world_size
        ):
            assert self._u8_group_name is not None
            return h3_ulysses_p2p_out(
                out, self._u8_group_name, heads_first, local_rows, self._u8_world_size
            )
        s_dim = 2 if heads_first else 1
        if out.shape[s_dim] < seq:
            pad = (
                (0, 0, 0, seq - out.shape[s_dim])
                if heads_first
                else (0, 0, 0, 0, 0, seq - out.shape[s_dim])
            )
            out = F.pad(out, pad)
        if heads_first:
            out = out.transpose(1, 2)
        return self.attn._output(out, batch, seq)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        valid_seq_len: Optional[int] = None,
        *,
        vsa_metadata=None,
        token_tags: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            self._ulysses_fused_qkv_p2p
            and vsa_metadata is None
            and h3_qkv_qk_norm_rope_p2p.can_use(
                enabled=self.fuse_qkv_qk_epilogue and self.fuse_qk_norm_rope,
                weight=self.qkv_proj.weight,
                norm_q_weight=self.norm_q.weight,
                norm_k_weight=self.norm_k.weight,
                hidden_states=hidden_states,
                rotary_emb=rotary_emb,
                group_name=self._u8_group_name,
            )
        ):
            assert rotary_emb is not None and self._u8_group_name is not None
            batch, local_rows = hidden_states.shape[:2]
            cos, sin = rotary_emb
            qkv = h3_qkv_qk_norm_rope_p2p(
                hidden_states.reshape(local_rows, hidden_states.shape[-1]),
                self.qkv_proj.weight,
                self.norm_q.weight,
                self.norm_k.weight,
                cos,
                sin,
                self._u8_group_name,
                self._p2p_heads_first,
            )
            out_4d = self._run_from_exchanged_qkv(
                qkv[0],
                qkv[1],
                qkv[2],
                batch=batch,
                local_rows=local_rows,
                key_padding_mask=key_padding_mask,
                valid_seq_len=valid_seq_len,
                timestep=timestep,
                token_tags=token_tags,
            )
            return self.to_out[0](out_4d.flatten(2))

        if (
            isinstance(self.attn, H3UlyssesAttention)
            and self._u8_group_name is not None
            and vsa_metadata is None
            and not self.use_async_ulysses
            and not self.attn.inner.support_fused_qkv()
        ):
            query, key, value = self._project_qkv(hidden_states, rotary_emb)
            batch, local_rows = query.shape[:2]
            shape = (batch, local_rows, self.local_num_attention_heads, self.head_dim)
            q4, k4, v4 = query.view(shape), key.view(shape), value.view(shape)
            if h3_ulysses_p2p_qkv.can_use(
                q4, k4, v4, group_name=self._u8_group_name, world_size=self._u8_world_size
            ):
                qkv = h3_ulysses_p2p_qkv(
                    q4, k4, v4, self._u8_group_name, self._p2p_heads_first, self._u8_world_size
                )
                out_4d = self._run_from_exchanged_qkv(
                    qkv[0],
                    qkv[1],
                    qkv[2],
                    batch=batch,
                    local_rows=local_rows,
                    key_padding_mask=key_padding_mask,
                    valid_seq_len=valid_seq_len,
                    timestep=timestep,
                    token_tags=token_tags,
                )
                return self.to_out[0](out_4d.flatten(2))

        return super().forward(
            hidden_states,
            rotary_emb=rotary_emb,
            key_padding_mask=key_padding_mask,
            timestep=timestep,
            valid_seq_len=valid_seq_len,
            vsa_metadata=vsa_metadata,
            token_tags=token_tags,
        )
