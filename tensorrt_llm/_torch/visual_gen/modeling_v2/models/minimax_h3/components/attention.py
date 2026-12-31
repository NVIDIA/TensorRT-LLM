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

from enum import Enum
from typing import Optional

import torch
from torch import nn

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.utils import Modality
from tensorrt_llm.visual_gen.sparse_attention import VideoSparseAttentionConfig

from ..ops.qkv_qk_rope import h3_qkv_qk_norm_rope
from ..ops.rope import apply_minimax_h3_qk_norm_rope_bf16, apply_minimax_h3_rotary_emb
from ..ops.vsa import H3VSAMetadata, h3_vsa_attention
from .attention_adapters.base import H3StepContext, filter_adapter_inputs
from .attention_adapters.dispatch import create_h3_attention
from .attention_adapters.runtime import H3AttentionRuntime
from .linear import Linear, shard_bounds
from .norm import PerHeadRMSNorm
from .ulysses_attention import H3UlyssesAttention, wrap_parallel_attention
from .ulysses_peer_write_attention import H3UlyssesPeerWriteAttention


class QKVMode(str, Enum):
    FUSE_QKV = "fuse_qkv"
    SEPARATE_QKV = "separate"


def _head_bounds(num_kv_heads: int, tp_size: int, rank: int, ulysses_size: int) -> tuple[int, int]:
    """Partition KV heads across TP ranks in complete Ulysses groups."""
    assert num_kv_heads % ulysses_size == 0
    groups = num_kv_heads // ulysses_size
    assert groups >= tp_size
    start, end = shard_bounds(groups, tp_size, rank)
    return start * ulysses_size, end * ulysses_size


def _dense_attention_model_config(model_config: DiffusionModelConfig) -> DiffusionModelConfig:
    """Return a shallow config copy with VSA disabled for non-video attention."""
    sparse_config = model_config.attention.sparse_attention_config
    if not isinstance(sparse_config, VideoSparseAttentionConfig):
        return model_config

    dense_config = model_config.model_copy(deep=False)
    dense_config.attention = model_config.attention.model_copy(deep=True)
    dense_config.attention.sparse_attention_config = None
    return dense_config


class MiniMaxH3RotaryPosEmbed(nn.Module):
    """Three-axis RoPE over packed ``(time, height, width)`` coordinates."""

    def __init__(self, rope_freq_dim: int = 16, rope_theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(
                "position_ids must have shape [sequence_length, 3], got "
                f"{list(position_ids.shape)}."
            )
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        freqs = torch.cat(freqs.unbind(dim=1), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


class MiniMaxH3Attention(nn.Module):
    """Full non-causal attention over H3's packed text, video and audio rows."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm_eps: float,
        model_config: DiffusionModelConfig,
        layer_idx: int,
        module_name: str,
        attention_runtime: H3AttentionRuntime | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = attention_head_dim
        self.qk_norm = True
        self.fuse_qk_norm_rope = True
        mapping = model_config.mapping
        vgm = model_config.visual_gen_mapping
        u = vgm.ulysses_size if vgm is not None else 1
        tp = mapping.tp_size if mapping else 1
        start, end = _head_bounds(num_attention_heads, tp, mapping.tp_rank if mapping else 0, u)
        self.local_num_attention_heads = self.local_num_key_value_heads = end - start
        self.local_q_dim = self.local_kv_dim = (end - start) * attention_head_dim
        self.use_async_ulysses = bool(u > 1 and model_config.parallel.async_ulysses)
        self.qkv_mode = QKVMode.SEPARATE_QKV if self.use_async_ulysses else QKVMode.FUSE_QKV
        dim = num_attention_heads * attention_head_dim
        shard = (start * attention_head_dim, end * attention_head_dim)
        column = "column" if tp > 1 else None
        linear_args = dict(
            bias=False,
            dtype=model_config.torch_dtype,
            mapping=mapping,
            quant_config=model_config.quant_config,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
        )
        if self.use_async_ulysses:
            for name in ("to_q", "to_k", "to_v"):
                setattr(
                    self,
                    name,
                    Linear(
                        hidden_size,
                        dim,
                        **linear_args,
                        tensor_parallel_mode=column,
                        reduce_output=False,
                        override_tp_sharding=shard,
                    ),
                )
        else:
            self.qkv_proj = Linear(
                hidden_size,
                3 * dim,
                **linear_args,
                tensor_parallel_mode=column,
                reduce_output=False,
                override_tp_sharding={name: shard for name in ("q", "k", "v")},
                fused_weight_shard_indices_mapping={
                    name: (i * self.local_q_dim, self.local_q_dim)
                    for i, name in enumerate(("q", "k", "v"))
                },
            )
        self.norm_q = PerHeadRMSNorm(
            hidden_size=attention_head_dim,
            eps=qk_norm_eps,
            dtype=model_config.torch_dtype,
            has_weights=True,
        )
        self.norm_k = PerHeadRMSNorm(
            hidden_size=attention_head_dim,
            eps=qk_norm_eps,
            dtype=model_config.torch_dtype,
            has_weights=True,
        )
        self.fuse_qkv_qk_epilogue = (
            not self.use_async_ulysses
            and not model_config.parallel.token_sharded_tp
            and h3_qkv_qk_norm_rope.supports_module(
                qkv_proj=self.qkv_proj,
                norm_q=self.norm_q,
                norm_k=self.norm_k,
                local_num_heads=self.local_num_attention_heads,
                local_num_kv_heads=self.local_num_key_value_heads,
                head_dim=self.head_dim,
            )
        )
        self.to_out = nn.ModuleList(
            [
                Linear(
                    dim,
                    hidden_size,
                    **linear_args,
                    tensor_parallel_mode="row" if tp > 1 else None,
                    reduce_output=tp > 1,
                    allreduce_strategy=model_config.allreduce_strategy,
                    override_tp_sharding=shard,
                )
            ]
        )
        runtime = attention_runtime if attention_runtime is not None else H3AttentionRuntime()
        inner = create_h3_attention(
            self._inner_attention_config(model_config),
            num_heads=self.local_num_attention_heads // u,
            head_dim=attention_head_dim,
            layer_idx=layer_idx,
            module_name=module_name,
            runtime=runtime,
        )
        self.attn = wrap_parallel_attention(
            inner,
            visual_gen_mapping=vgm,
            async_ulysses=self.use_async_ulysses,
            runtime=runtime,
            fused_qkv_epilogue=self.fuse_qkv_qk_epilogue,
            peer_write=model_config.extra_attrs.get("ulysses_peer_write", True),
            config=model_config,
        )
        # Whether the fused QKV kernel of this layer stores into the Ulysses head owners.
        self._peer_push = isinstance(self.attn, H3UlyssesPeerWriteAttention) and self.attn.peer_push

    def _inner_attention_config(self, model_config: DiffusionModelConfig) -> DiffusionModelConfig:
        return _dense_attention_model_config(model_config)

    def get_qkv(self, x):
        if self.use_async_ulysses:
            return self.to_q(x), self.to_k(x), self.to_v(x)
        return self.qkv_proj(x).split(self.local_q_dim, dim=-1)

    def _attn_impl(self, q, k, v, **kwargs):
        batch, seq = q.shape[:2]
        shape = (batch, seq, self.local_num_attention_heads, self.head_dim)
        q, k, v = q.view(shape), k.view(shape), v.view(shape)
        heads_first = self.attn.heads_first
        if heads_first:
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        filtered = filter_adapter_inputs(getattr(self.attn, "inner", self.attn), kwargs)
        out = self.attn.forward(
            q=q, k=k, v=v, batch_size=batch, seq_len=seq, seq_len_kv=seq, **filtered
        )
        if heads_first:
            out = out.transpose(1, 2)
        return out.flatten(2)

    def _use_fused_qk_norm_rope(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> bool:
        if not self.fuse_qk_norm_rope or not self.qk_norm or self.qkv_mode != QKVMode.FUSE_QKV:
            return False
        if self.local_num_attention_heads != self.local_num_key_value_heads or self.head_dim != 128:
            return False
        for norm in (self.norm_q, self.norm_k):
            if norm.allreduce is not None or norm.use_gemma or norm.weight.dtype != torch.bfloat16:
                return False
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 3
        ):
            return False
        cos, sin = rotary_emb
        tp = self.qkv_proj._token_tp
        # QKV gathers the full padded sequence before the separate norm and RoPE kernel.
        seq_len = tp.plan.seq_len if tp is not None else hidden_states.shape[1]
        if (
            cos.shape != (seq_len, cos.shape[-1])
            or sin.shape != cos.shape
            or cos.shape[-1] % 32
            or cos.shape[-1] > self.head_dim
        ):
            return False
        if torch.is_grad_enabled() and any(
            t.requires_grad
            for t in (hidden_states, cos, sin, self.norm_q.weight, self.norm_k.weight)
        ):
            return False
        return True

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        valid_seq_len: Optional[int] = None,
        vsa_metadata: H3VSAMetadata | None = None,
        token_tags: torch.Tensor | Modality | None = None,
        step_context: H3StepContext | None = None,
    ) -> torch.Tensor:
        if self.use_async_ulysses:
            return self.forward_async(
                hidden_states,
                rotary_emb,
                key_padding_mask=key_padding_mask,
                timestep=timestep,
                valid_seq_len=valid_seq_len,
                token_tags=token_tags,
                step_context=step_context,
            )
        # The QKV GEMM of a peer-write layer stores Q/K/V straight into the Ulysses head owners.
        if self._peer_push and self.fuse_qk_norm_rope and rotary_emb is not None:
            pushed = self._forward_peer_push(
                hidden_states,
                rotary_emb,
                key_padding_mask=key_padding_mask,
                discard_padded_queries=True,
                valid_seq_len=valid_seq_len,
                timestep=timestep,
                token_tags=token_tags,
                step_context=step_context,
            )
            if pushed is not None:
                return self.to_out[0](pushed)
        query, key, value = self._project_qkv(hidden_states, rotary_emb)
        hidden_states = self._attn_impl(
            query,
            key,
            value,
            key_padding_mask=key_padding_mask,
            discard_padded_queries=True,
            valid_seq_len=valid_seq_len,
            timestep=timestep,
            token_tags=token_tags,
            step_context=step_context,
        )
        return self.to_out[0](hidden_states)

    def _forward_peer_push(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        **kwargs: object,
    ) -> torch.Tensor | None:
        """Project, exchange and attend with the QKV GEMM storing into the Ulysses head owners.

        Returns the attention output ``[batch, rows, heads * head_dim]``, the input of
        ``to_out`` (a borrowed view: feed ``to_out`` at once), or None when this call cannot
        push and takes the regular path.
        """
        assert isinstance(self.attn, H3UlyssesPeerWriteAttention)
        out = self.attn.forward_push(
            hidden_states,
            rotary_emb,
            self.qkv_proj.weight,
            self.norm_q.weight,
            self.norm_k.weight,
            filter_adapter_inputs(self.attn.inner, kwargs),
        )
        return None if out is None else out.flatten(2)

    def _project_qkv(self, hidden_states, rotary_emb):
        batch_size, sequence_length = hidden_states.shape[:2]
        if h3_qkv_qk_norm_rope.can_use(
            enabled=self.fuse_qkv_qk_epilogue and self.fuse_qk_norm_rope,
            weight=self.qkv_proj.weight,
            norm_q_weight=self.norm_q.weight,
            norm_k_weight=self.norm_k.weight,
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
        ):
            assert rotary_emb is not None
            cos, sin = rotary_emb
            q_2d, k_2d, v_2d = h3_qkv_qk_norm_rope(
                hidden_states.reshape(sequence_length, hidden_states.shape[-1]),
                self.qkv_proj.weight,
                self.norm_q.weight,
                self.norm_k.weight,
                cos,
                sin,
            )
            return (
                q_2d.view(batch_size, sequence_length, self.local_q_dim),
                k_2d.view(batch_size, sequence_length, self.local_kv_dim),
                v_2d.view(batch_size, sequence_length, self.local_kv_dim),
            )
        if rotary_emb is not None and self._use_fused_qk_norm_rope(hidden_states, rotary_emb):
            qkv = self.qkv_proj(hidden_states)
            value = qkv.split([self.local_q_dim, self.local_kv_dim, self.local_kv_dim], dim=-1)[2]
            cos, sin = rotary_emb
            query, key = apply_minimax_h3_qk_norm_rope_bf16(
                qkv,
                self.norm_q.weight,
                self.norm_k.weight,
                cos,
                sin,
                self.norm_q.variance_epsilon,
                self.local_num_attention_heads,
                self.head_dim,
            )
        else:
            query, key, value = self.get_qkv(hidden_states)
            # A token-sharded column projection gathers the full padded sequence.
            batch_size, sequence_length = query.shape[:2]
            query = query.view(
                batch_size, sequence_length, self.local_num_attention_heads, self.head_dim
            )
            key = key.view(
                batch_size, sequence_length, self.local_num_key_value_heads, self.head_dim
            )
            query, key = self.norm_q(query), self.norm_k(key)
            if rotary_emb is not None:
                query = apply_minimax_h3_rotary_emb(query, *rotary_emb)
                key = apply_minimax_h3_rotary_emb(key, *rotary_emb)
            query = query.flatten(2)
            key = key.flatten(2)
        return query, key, value

    def forward_async(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        valid_seq_len: Optional[int] = None,
        token_tags: torch.Tensor | Modality | None = None,
        step_context: H3StepContext | None = None,
    ) -> torch.Tensor:
        batch_size, sequence_length = hidden_states.shape[:2]
        head_dim = self.head_dim

        def project(linear: Linear, heads: int, norm: PerHeadRMSNorm) -> torch.Tensor:
            states = norm(linear(hidden_states).view(batch_size, sequence_length, heads, head_dim))
            if rotary_emb is not None:
                states = apply_minimax_h3_rotary_emb(states, *rotary_emb)
            return states

        def compute_q() -> torch.Tensor:
            return project(self.to_q, self.local_num_attention_heads, self.norm_q)

        def compute_k() -> torch.Tensor:
            return project(self.to_k, self.local_num_key_value_heads, self.norm_k)

        def compute_v() -> torch.Tensor:
            return self.to_v(hidden_states).view(
                batch_size, sequence_length, self.local_num_key_value_heads, head_dim
            )

        filtered = filter_adapter_inputs(
            getattr(self.attn, "inner", self.attn),
            {
                "key_padding_mask": key_padding_mask,
                "discard_padded_queries": True,
                "valid_seq_len": valid_seq_len,
                "timestep": timestep,
                "token_tags": token_tags,
                "step_context": step_context,
            },
        )
        assert isinstance(self.attn, H3UlyssesAttention)
        out_4d = self.attn.forward_async(
            compute_q,
            compute_k,
            compute_v,
            **filtered,
        )
        batch_size, local_seq_len = out_4d.shape[:2]
        return self.to_out[0](out_4d.reshape(batch_size, local_seq_len, -1))


class MiniMaxH3VSAAttention(MiniMaxH3Attention):
    """Apply a checkpoint's learned compression gate to the mixed-modality VSA output."""

    def __init__(
        self, *, model_config, hidden_size, num_attention_heads, attention_head_dim, **kwargs
    ):
        mapping = model_config.visual_gen_mapping or model_config.mapping
        if mapping.world_size != 1:
            raise ValueError("MiniMax-H3 VSA currently supports a single GPU.")
        super().__init__(
            model_config=model_config,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            **kwargs,
        )
        self.to_gate_compress = Linear(
            hidden_size,
            num_attention_heads * attention_head_dim,
            bias=False,
            dtype=model_config.torch_dtype,
            mapping=model_config.mapping,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
        )

    def _inner_attention_config(self, model_config: DiffusionModelConfig) -> DiffusionModelConfig:
        if isinstance(model_config.attention.sparse_attention_config, VideoSparseAttentionConfig):
            return model_config
        return model_config.model_copy(
            deep=False,
            update={
                "attention": model_config.attention.model_copy(
                    update={"sparse_attention_config": VideoSparseAttentionConfig()}
                )
            },
        )

    def forward(
        self,
        hidden_states,
        rotary_emb=None,
        key_padding_mask=None,
        timestep=None,
        valid_seq_len=None,
        vsa_metadata: H3VSAMetadata | None = None,
        token_tags=None,
        step_context: H3StepContext | None = None,
    ):
        if vsa_metadata is None:
            raise RuntimeError("MiniMax-H3 VSA requires packed-sequence metadata.")
        q, k, v = self._project_qkv(hidden_states, rotary_emb)
        shape = (*hidden_states.shape[:2], self.local_num_attention_heads, self.head_dim)
        gate = self.to_gate_compress(hidden_states).view(shape)
        attn_impl = (
            self._attn_impl
            if step_context is None
            else (
                lambda qt, kt, vt, **kw: self._attn_impl(
                    qt, kt, vt, step_context=step_context, **kw
                )
            )
        )
        out = h3_vsa_attention(
            q.view(shape),
            k.view(shape),
            v.view(shape),
            gate,
            vsa_metadata,
            attn_impl,
        )
        return self.to_out[0](out.flatten(2))
