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
"""Translated Lara Mini for the PyTorch backend.

Each layer is a token mixer followed by a mixture of experts with one ungated shared
expert. ``config.layer_types`` sets the mixer: a Gated DeltaNet (``linear_attention``),
sliding-window attention with RoPE (``sliding_attention``) or global attention without
positional encoding (``full_attention``). The router computes fp32 logits.
"""

from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.models.modeling_utils import QuantConfig

from ..attention.backends import AttentionMetadata
from ..attention.backends.interface import (
    PositionalEmbeddingParams,
    PredefinedAttentionMask,
    RopeParams,
)
from ..attention.qk_norm_attention import QKNormRoPEAttention
from ..configs.lara_mini import LaraMiniConfig
from ..distributed import AllReduce
from ..model_config import ModelConfig
from ..modules.decoder_layer import DecoderLayer
from ..modules.embedding import Embedding
from ..modules.fla.gdn_metadata import GDNMambaMetadata, gdn_metadata_for_batch
from ..modules.gated_mlp import GatedMLP
from ..modules.linear import TensorParallelMode
from ..modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet
from ..modules.rms_norm import RMSNorm
from ..moe.fused_moe import RenormalizeMoeRoutingMethod, create_moe
from ..pyexecutor.config_utils import MambaKVCacheParams, build_mamba_kv_cache_params
from ..recurrent_state_spec import RecurrentStateSpec, recurrent_state_spec_from_mamba_params
from ..speculative import SpecMetadata
from ..utils import AuxStreamType
from .checkpoints.base_weight_mapper import BaseWeightMapper
from .modeling_speculative import SpecDecOneEngineForCausalLM
from .modeling_utils import DecoderModel, moe_experts_quant_config, register_auto_model

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs


def get_lara_mini_cache_params(
    config: LaraMiniConfig, *, quant_config: QuantConfig | None = None
) -> MambaKVCacheParams:
    """Return the GDN state geometry: the Gated DeltaNet layers keep recurrent state, the
    sliding-window and global layers keep KV cache."""
    recurrent_mask = [layer_type == "linear_attention" for layer_type in config.layer_types]
    return build_mamba_kv_cache_params(
        config,
        state_size=config.linear_key_head_dim,
        conv_kernel=config.linear_conv_kernel_dim,
        num_heads=config.linear_num_value_heads,
        n_groups=config.linear_num_key_heads,
        head_dim=config.linear_value_head_dim,
        mamba_mask=recurrent_mask,
        target_full_attn_mask=[not is_recurrent for is_recurrent in recurrent_mask],
        quant_config=quant_config,
    )


class LaraMiniAttention(QKNormRoPEAttention):
    """Attention with q/k RMSNorm: RoPE and a window on the sliding layers, neither on the
    global layers."""

    def __init__(self, model_config: ModelConfig[LaraMiniConfig], layer_idx: int):
        config = model_config.pretrained_config
        is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        self.attention_window_size = config.sliding_window if is_sliding else None
        pos_embd_params = None
        if is_sliding:
            pos_embd_params = PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gpt_neox,
                rope=RopeParams.from_config(config),
            )
        super().__init__(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            max_position_embeddings=config.max_position_embeddings,
            bias=config.attention_bias,
            pos_embd_params=pos_embd_params,
            skip_rope=not is_sliding,
            fuse_qk_norm_rope=is_sliding,
            layer_idx=layer_idx,
            dtype=config.torch_dtype,
            config=model_config,
        )

    def forward(
        self,
        position_ids: torch.IntTensor | None,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        attention_mask: PredefinedAttentionMask = PredefinedAttentionMask.CAUSAL,
        **kwargs,
    ) -> torch.Tensor:
        return super().forward(
            position_ids=position_ids,
            hidden_states=hidden_states,
            attn_metadata=attn_metadata,
            attention_mask=attention_mask,
            attention_window_size=self.attention_window_size,
            **kwargs,
        )


class LaraMiniGate(nn.Module):
    """Router that computes fp32 logits from the bf16 weight, as the model was trained."""

    def __init__(self, hidden_size: int, num_experts: int, top_k: int, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty((num_experts, hidden_size), dtype=dtype), requires_grad=False
        )
        self.routing_method = RenormalizeMoeRoutingMethod(top_k=top_k)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.ops.trtllm.cublas_mm(
            hidden_states, self.weight.t(), bias=None, out_dtype=torch.float32
        )


class LaraMiniMoE(nn.Module):
    """Routed experts plus one ungated shared expert, summed before a single all-reduce."""

    def __init__(
        self,
        model_config: ModelConfig[LaraMiniConfig],
        layer_idx: int,
        aux_stream_dict: dict[AuxStreamType, torch.cuda.Stream],
    ):
        super().__init__()
        config = model_config.pretrained_config
        if not config.norm_topk_prob:
            raise ValueError("Lara Mini only supports norm_topk_prob=True")
        mapping = model_config.mapping
        self.gate = LaraMiniGate(
            config.hidden_size, config.num_experts, config.num_experts_per_tok, config.torch_dtype
        )
        self.experts = create_moe(
            num_experts=config.num_experts,
            routing_method=self.gate.routing_method,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            aux_stream_dict=aux_stream_dict,
            dtype=config.torch_dtype,
            reduce_results=False,
            model_config=model_config,
            override_quant_config=moe_experts_quant_config(
                model_config, f"model.layers.{layer_idx}.mlp.experts"
            ),
            layer_idx=layer_idx,
        )
        # Under attention DP each rank holds different tokens, so the shared expert
        # cannot be TP-sharded: every rank keeps it whole.
        self.shared_expert = GatedMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.shared_expert_intermediate_size,
            bias=False,
            dtype=config.torch_dtype,
            config=model_config,
            overridden_tp_size=1 if mapping.enable_attention_dp else None,
            is_shared_expert=True,
            reduce_output=False,
        )
        self.allreduce = None
        if mapping.tp_size > 1 and not mapping.enable_attention_dp:
            self.allreduce = AllReduce(mapping=mapping, strategy=model_config.allreduce_strategy)

    def forward(
        self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> torch.Tensor:
        router_logits = self.gate(hidden_states)
        routed_output = self.experts(
            hidden_states,
            router_logits,
            all_rank_num_tokens=attn_metadata.all_rank_num_tokens,
        )
        output = routed_output + self.shared_expert(hidden_states)
        if self.allreduce is not None:
            output = self.allreduce(output)
        return output


class LaraMiniDecoderLayer(DecoderLayer):
    def __init__(
        self,
        model_config: ModelConfig[LaraMiniConfig],
        layer_idx: int,
        aux_stream_dict: dict[AuxStreamType, torch.cuda.Stream],
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.layer_idx = layer_idx
        self.is_linear_attention = config.layer_types[layer_idx] == "linear_attention"
        if self.is_linear_attention:
            self.linear_attn = Qwen3NextGatedDeltaNet(
                model_config, aux_stream_dict[AuxStreamType.Attention], layer_idx
            )
        else:
            self.self_attn = LaraMiniAttention(model_config, layer_idx)
        self.mlp = LaraMiniMoE(model_config, layer_idx, aux_stream_dict)
        self.input_layernorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )
        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )

    def forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        residual: torch.Tensor | None,
        mamba_metadata: GDNMambaMetadata | None,
        spec_metadata: SpecMetadata | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        if self.is_linear_attention:
            hidden_states = self.linear_attn(
                hidden_states, attn_metadata, mamba_metadata, spec_metadata=spec_metadata
            )
        else:
            hidden_states = self.self_attn(
                position_ids=position_ids,
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                **kwargs,
            )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states, attn_metadata)

        if spec_metadata is not None:
            spec_metadata.maybe_capture_hidden_states(self.layer_idx, hidden_states, residual)
        return hidden_states, residual


class LaraMiniModel(DecoderModel):
    def __init__(self, model_config: ModelConfig[LaraMiniConfig]):
        super().__init__(model_config)
        config = model_config.pretrained_config
        aux_stream_dict = {
            AuxStreamType.Attention: torch.cuda.Stream(),
            AuxStreamType.MoeChunkingOverlap: torch.cuda.Stream(),
            AuxStreamType.MoeBalancer: torch.cuda.Stream(),
            AuxStreamType.MoeOutputMemset: torch.cuda.Stream(),
        }
        self.embed_tokens = Embedding(
            config.vocab_size,
            config.hidden_size,
            dtype=config.torch_dtype,
            mapping=model_config.mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            gather_output=True,
        )
        self.layers = nn.ModuleList(
            [
                LaraMiniDecoderLayer(model_config, layer_idx, aux_stream_dict)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        spec_metadata: SpecMetadata | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, "
                "and must specify either one"
            )
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        mamba_metadata = gdn_metadata_for_batch(attn_metadata)
        hidden_states = inputs_embeds
        residual = None
        for decoder_layer in self.layers:
            hidden_states, residual = decoder_layer(
                position_ids=position_ids,
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                residual=residual,
                mamba_metadata=mamba_metadata,
                spec_metadata=spec_metadata,
                **kwargs,
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


@register_auto_model("LaraMiniForCausalLM")
class LaraMiniForCausalLM(SpecDecOneEngineForCausalLM[LaraMiniModel, LaraMiniConfig]):
    mamba_metadata_cls = GDNMambaMetadata

    def __init__(self, model_config: ModelConfig[LaraMiniConfig]):
        super().__init__(LaraMiniModel(model_config), model_config)

    @classmethod
    def get_model_defaults(cls, llm_args: "TorchLlmArgs") -> dict:
        """Disable block reuse until a snapshot policy is configured."""
        return {"kv_cache_config": {"enable_block_reuse": False}}

    @classmethod
    def get_preferred_transceiver_runtime(
        cls, pretrained_config: object | None = None
    ) -> Literal["PYTHON"]:
        """Use the Python transceiver for hybrid-state transfers."""
        return "PYTHON"

    @staticmethod
    def requires_kv_cache_manager_v2(pretrained_config: LaraMiniConfig | None = None) -> bool:
        """The V1 hybrid managers do not hold this family's state."""
        return True

    @staticmethod
    def get_recurrent_state_spec(
        pretrained_config: LaraMiniConfig, *, quant_config: QuantConfig | None = None
    ) -> RecurrentStateSpec:
        """Declare the GDN state of the linear-attention layers."""
        params = get_lara_mini_cache_params(pretrained_config, quant_config=quant_config)
        return recurrent_state_spec_from_mamba_params(params, conv_sections="q_k_v")

    @staticmethod
    def get_recurrent_kv_cache_manager_cls(pretrained_config: LaraMiniConfig) -> type:
        """Return the cache manager that holds the GDN state."""
        from ..modules.fla.cache_manager import Qwen35HybridCacheManager

        return Qwen35HybridCacheManager

    def load_weights(
        self,
        weights: dict,
        weight_mapper: BaseWeightMapper,
        params_map: dict[str, str] | None = None,
        allow_partial_loading: bool = False,
    ) -> None:
        new_weights = weight_mapper.preprocess_weights(
            weights, allow_partial_loading=allow_partial_loading
        )
        # The entries the mapper keeps alias the source tensors: drop the source so the
        # load can free them as it consumes `new_weights`.
        if hasattr(weights, "clear"):
            weights.clear()
        super().load_weights(
            new_weights,
            weight_mapper=weight_mapper,
            params_map=params_map,
            allow_partial_loading=allow_partial_loading,
        )
