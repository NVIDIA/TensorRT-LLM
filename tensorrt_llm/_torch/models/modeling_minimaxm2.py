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

from typing import Dict, List, Literal, Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._ipc_utils import can_access_peer
from tensorrt_llm.functional import AllReduceStrategy, PositionEmbeddingType
from tensorrt_llm.mapping import Mapping

from ..attention.attention import Attention
from ..attention.backends import AttentionMetadata
from ..attention.backends.interface import PositionalEmbeddingParams, RopeParams
from ..distributed import AllReduce, MiniMaxAllReduceRMS, allreduce_workspace_ipc_failed
from ..models.modeling_utils import ModelConfig
from ..modules.decoder_layer import DecoderLayer
from ..modules.embedding import Embedding
from ..modules.linear import Linear, TensorParallelMode, copy_weight, load_weight_shard
from ..modules.rms_norm import RMSNorm
from ..moe.fused_moe import MiniMaxM2MoeRoutingMethod, create_moe
from ..utils import AuxStreamType
from .modeling_utils import (
    DecoderModel,
    DecoderModelForCausalLM,
    moe_experts_quant_config,
    register_auto_model,
)


# MiniMax M2/M2.1 requires the implementation of the following two additional components:
#  1. MoE routing method: Currently, TRT-LLM does not support
#     the following routing method: sigmoid -> add bias -> topk -> renorm.
#  2. QK layer normalization needs to be performed across the head_num * head_size dimension,
#     which conflicts with the current TP-mode attention logic.
# For the better performance, we suggest to enable attention DP when using MiniMax M2/M2.1 model.
class _EScoreCorrectionBiasHolder(nn.Module):
    """Holds e_score_correction_bias so the generic weight loader visits it with a narrow
    prefix (block_sparse_moe.e_score_correction_bias). This avoids mark_consumed deleting
    the whole block_sparse_moe prefix before gate and experts.backend load (see #11119).
    """

    def __init__(self, num_experts: int):
        super().__init__()
        self.e_score_correction_bias = nn.Parameter(
            torch.empty((num_experts), dtype=torch.float32), requires_grad=False
        )

    def load_weights(self, weights: List[Dict]):
        assert len(weights) == 1
        w = weights[0]
        # MiniMax M2: HF key is prefix.e_score_correction_bias, so filter_weights yields {"": tensor}.
        src = w[""]
        self.e_score_correction_bias.copy_(src[:].to(self.e_score_correction_bias.dtype))


class MiniMaxM2MoE(nn.Module):
    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        aux_stream: torch.cuda.Stream,
        layer_idx: Optional[int] = None,
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.intermediate_size
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.enable_attention_dp = model_config.mapping.enable_attention_dp

        # moe gate (linear layer) only runs in half/full precision for now
        self.gate = Linear(
            self.hidden_dim, self.num_experts, bias=False, dtype=torch.float32, quant_config=None
        )

        reduce_results = True
        self.experts = create_moe(
            routing_method=MiniMaxM2MoeRoutingMethod(
                top_k=self.top_k,
                num_experts=self.num_experts,
                callable_e_score_correction_bias=lambda: self.e_score_correction_bias.e_score_correction_bias,
            ),
            num_experts=self.num_experts,
            aux_stream_dict={AuxStreamType.MoeChunkingOverlap: aux_stream},
            reduce_results=reduce_results,
            model_config=model_config,
            override_quant_config=moe_experts_quant_config(
                model_config, f"model.layers.{layer_idx}.block_sparse_moe.experts"
            ),
            layer_idx=layer_idx,
        )
        # Holder ensures generic loader only marks block_sparse_moe.e_score_correction_bias
        # consumed, so gate and experts.backend can still load (see #11119).
        self.e_score_correction_bias = _EScoreCorrectionBiasHolder(self.num_experts)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        lora_params: Optional[dict] = None,
    ) -> torch.Tensor:
        all_rank_num_tokens = attn_metadata.all_rank_num_tokens
        hidden_states_f32 = hidden_states.to(torch.float32)
        router_logits = self.gate(hidden_states_f32)
        final_hidden_states = self.experts(
            hidden_states,
            router_logits,
            all_rank_num_tokens=all_rank_num_tokens,
            use_dp_padding=False,
            lora_params=lora_params,
        )
        return final_hidden_states


# We use all_reduce across all tp gpus to get the rms norm variance sum
class MiniMaxRMSNorm(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        eps: float,
        mapping: Mapping,
        dtype: torch.dtype = torch.bfloat16,
        head_dim: Optional[int] = None,
    ):
        super().__init__()
        self.mapping = mapping
        # for attention input, tp_size * hidden_size = head_num * head_size
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype), requires_grad=False)
        self.hidden_size = hidden_size
        self.eps = eps
        self.dtype = dtype
        self.head_dim = head_dim
        self.is_p2p_supported = can_access_peer(mapping)
        self.all_reduce = AllReduce(mapping=self.mapping, strategy=AllReduceStrategy.NCCL)

        self.minimax_all_reduce_rms = MiniMaxAllReduceRMS(mapping=self.mapping)
        # MiniMaxAllReduceRMS has no NCCL path: use the one below without CUDA IPC.
        self.is_p2p_supported = self.is_p2p_supported and not allreduce_workspace_ipc_failed(
            self.mapping
        )

    def load_weights(self, weights: List[Dict]):
        assert len(weights) == 1
        src = weights[0]["weight"]
        # When num_total_heads < tp_size (e.g. 8 KV heads, tp=16), the checkpoint weight
        # [num_total_heads * head_dim] is smaller than what TP sharding expects
        # [tp_size * local_hidden_size]. Replicate at the head level before sharding,
        # consistent with how duplicate_kv_weight handles k_proj/v_proj.
        full_size = self.mapping.tp_size * self.hidden_size
        if src.shape[0] < full_size and self.head_dim is not None:
            assert src.shape[0] % self.head_dim == 0, (
                f"checkpoint weight size {src.shape[0]} is not divisible by head_dim {self.head_dim}"
            )
            num_total_heads = src.shape[0] // self.head_dim
            assert self.mapping.tp_size % num_total_heads == 0, (
                f"tp_size {self.mapping.tp_size} must be divisible by num_total_heads {num_total_heads} "
                f"for head-level weight replication"
            )
            reps = self.mapping.tp_size // num_total_heads
            src = (
                src.reshape(num_total_heads, self.head_dim)
                .repeat_interleave(reps, dim=0)
                .reshape(-1)
            )
        weight = load_weight_shard(
            src,
            tensor_parallel_size=self.mapping.tp_size,
            tensor_parallel_rank=self.mapping.tp_rank,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
        )
        copy_weight(self.weight, weight)

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.contiguous()
        if not self.is_p2p_supported:
            # Inter-node TP or unusable CUDA IPC: fall back to NCCL all-reduce of
            # partial sum-of-squares followed by local RMS normalization.
            hidden_f32 = hidden_states.float()
            local_sum_sq = hidden_f32.pow(2).sum(-1, keepdim=True)
            total_sum_sq = self.all_reduce(local_sum_sq)
            total_hidden = self.hidden_size * self.mapping.tp_size
            rms_inv = torch.rsqrt(total_sum_sq / total_hidden + self.eps)
            return (hidden_f32 * rms_inv).to(hidden_states.dtype) * self.weight
        rms_norm_out = self.minimax_all_reduce_rms(hidden_states, self.weight, self.eps)
        return rms_norm_out


# It's a little bit tricky to implement special qk norm
# because rms dim is hidden_size * num_heads, not hidden_size, after qkv linear,
# the result size is hidden_size * num_heads / tp_size.
# Actually, we have two strategies to implement qk norm attention:
# 1. the first linear layer is not col parallel, then we can use the normal rms layer norm. each attention use full qkv
# 2. we use col parallel linear layer, then we use allgather to gather qkv from all gpus,
#    then we use rms norm on q and k. Finally, we split qkv to each gpus and continue.
# for better performance, we choose the second strategy here.
# Most adaptions are from QKNormRoPEAttention.
class MiniMaxM2Attention(Attention):
    def __init__(
        self,
        *,
        model_config: ModelConfig[PretrainedConfig],
        layer_idx: Optional[int] = None,
    ):
        config = model_config.pretrained_config
        self.pretrained_config = config

        super().__init__(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            max_position_embeddings=config.max_position_embeddings,
            bias=False,
            pos_embd_params=PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gpt_neox,
                rope=RopeParams.from_config(config),
            ),
            rope_fusion=True,
            layer_idx=layer_idx,
            dtype=config.torch_dtype,
            config=model_config,
        )
        if self.qkv_proj.mapping.tp_size > 1:
            self.q_norm = MiniMaxRMSNorm(
                hidden_size=self.q_size,
                eps=config.rms_norm_eps,
                mapping=self.qkv_proj.mapping,
                dtype=config.torch_dtype,
                head_dim=self.head_dim,
            )
            self.k_norm = MiniMaxRMSNorm(
                hidden_size=self.kv_size,
                eps=config.rms_norm_eps,
                mapping=self.qkv_proj.mapping,
                dtype=config.torch_dtype,
                head_dim=self.head_dim,
            )
        else:
            self.q_norm = RMSNorm(
                hidden_size=self.q_size * self.tp_size,
                eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )
            self.k_norm = RMSNorm(
                hidden_size=self.kv_size * self.tp_size,
                eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )

    def apply_qk_norm(self, q, k):
        if self.qkv_proj.mapping.tp_size > 1:
            if not self.q_norm.is_p2p_supported:
                # Inter-node TP or unusable CUDA IPC: fall back to separate
                # per-tensor NCCL-based norm.
                return self.q_norm(q), self.k_norm(k)
            q = q.contiguous()
            k = k.contiguous()
            q, k = self.q_norm.minimax_all_reduce_rms.forward_qk(
                q, k, self.q_norm.weight, self.k_norm.weight, self.q_norm.eps
            )
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)
        return q, k

    def apply_rope(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        position_ids: torch.Tensor,
    ):
        """
        The apply_rope method is called in the forward method of the Attention class.
        The apply_rope method is overridden in this class to apply QK norm and RoPE to the input tensor.
        """
        # Apply QK norm before RoPE.
        q, k, v = self.split_qkv(q, k, v)
        q, k = self.apply_qk_norm(q, k)
        return super().apply_rope(q, k, v, position_ids)


class MiniMaxM2DecoderLayer(DecoderLayer):
    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        layer_idx: int,
        aux_stream: torch.cuda.Stream,
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.hidden_size = config.hidden_size

        self.self_attn = MiniMaxM2Attention(model_config=model_config, layer_idx=layer_idx)

        self.block_sparse_moe = MiniMaxM2MoE(
            model_config=model_config, aux_stream=aux_stream, layer_idx=layer_idx
        )

        self.input_layernorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )

        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )
        self.mapping = model_config.mapping
        self.layer_idx = layer_idx

    def forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        residual: Optional[torch.Tensor],
        lora_params: Optional[dict] = None,
        **kwargs,
    ) -> torch.Tensor:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        # Self Attention
        hidden_states = self.self_attn(
            position_ids=position_ids,
            hidden_states=hidden_states,
            attn_metadata=attn_metadata,
            lora_params=lora_params,
            **kwargs,
        )

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.block_sparse_moe(hidden_states, attn_metadata, lora_params=lora_params)
        return hidden_states, residual


class MiniMaxM2Model(DecoderModel):
    def __init__(self, model_config: ModelConfig[PretrainedConfig]):
        super().__init__(model_config)
        # add this for kv cache initialization (if we use bf16 for kv cache)
        quant_config = model_config.quant_config
        if quant_config is None or (
            (not quant_config.quant_mode.has_fp8_kv_cache())
            and (not quant_config.quant_mode.has_fp4_kv_cache())
        ):
            model_config.pretrained_config.torch_dtype = torch.bfloat16
        config = model_config.pretrained_config
        self.vocab_size = config.vocab_size
        self.aux_stream = torch.cuda.Stream()

        self.embed_tokens = Embedding(
            config.vocab_size,
            config.hidden_size,
            dtype=config.torch_dtype,
            enable_torch_compile_for_embedding=model_config.enable_torch_compile_for_embedding,
        )

        self.layers = nn.ModuleList(
            [
                MiniMaxM2DecoderLayer(model_config, layer_idx, self.aux_stream)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        hidden_states = inputs_embeds

        residual = None
        for decoder_layer in self.layers:
            hidden_states, residual = decoder_layer(
                position_ids=position_ids,
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                residual=residual,
                **kwargs,
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


@register_auto_model("MiniMaxM2ForCausalLM")
class MiniMaxM2ForCausalLM(DecoderModelForCausalLM[MiniMaxM2Model, PretrainedConfig]):
    supports_prompt_embeds = True

    @classmethod
    def get_preferred_kv_cache_manager_version(
        cls, pretrained_config: object | None = None
    ) -> Literal["V2"]:
        """Prefer KV cache manager V2 for MiniMax M2."""
        return "V2"

    def __init__(self, model_config: ModelConfig[PretrainedConfig]):
        super().__init__(
            MiniMaxM2Model(model_config),
            config=model_config,
            hidden_size=model_config.pretrained_config.hidden_size,
            vocab_size=model_config.pretrained_config.vocab_size,
        )
