# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The embedded BF16 attention and latent-MoE next-token predictor."""

from collections.abc import Callable, Mapping

import torch
from torch import nn

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.speculative.interface import SpecMetadata
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy

from ..adp_moe_config import moe_token_cap
from ..attention import ATTENTION_CONSTANTS, attention_step_args
from ..checkpoint import rms_norm_epsilon
from ..ops.moe.bf16_moe_relu2 import bf16_moe_relu2

_ALLREDUCE = int(AllReduceStrategy.AUTO)
_SUM = int(AllReduceFusionOp.NONE)


class SharedHead(nn.Module):
    """Project the draft's final normalized activation with the target LM head."""

    plain_lm_head_projection = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Module,
        attn_metadata: TrtllmAttentionMetadata,
        return_context_logits: bool = False,
    ) -> torch.Tensor:
        if not return_context_logits:
            last_rows = attn_metadata.seq_lens_cuda.cumsum(0, dtype=torch.long) - 1
            hidden_states = hidden_states[last_rows]
        return lm_head(hidden_states, gather_output=True, is_spec_decoding_head=True)


class UltraMtpLayer(nn.Module):
    """Run one prediction step; the runtime repeats this layer for a linear draft."""

    def __init__(
        self, model_config: ModelConfig, layer_idx: int, aux_stream_dict: dict | None = None
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        hidden = cfg.hidden_size
        self.eps = rms_norm_epsilon(cfg)
        self.head_dim = cfg.head_dim
        self.q_heads = cfg.num_attention_heads // mapping.tp_size
        self.q_rows = self.q_heads * self.head_dim
        self.tp_rank = mapping.tp_rank
        self.kv_rank = self.tp_rank * cfg.num_key_value_heads // mapping.tp_size
        self.shared_width = cfg.moe_shared_expert_intermediate_size // mapping.tp_size
        self.ep_size = mapping.moe_ep_size
        self.ep_rank = mapping.moe_ep_rank
        self.moe_token_cap = moe_token_cap(model_config)
        self.use_fused_finalize = not model_config.moe_disable_finalize_fusion
        self.num_local_experts = cfg.n_routed_experts // self.ep_size
        self.top_k = cfg.num_experts_per_tok
        self.routed_scale = float(cfg.routed_scaling_factor)
        self.mapping = mapping
        latent, intermediate = cfg.moe_latent_size, cfg.moe_intermediate_size

        shapes = {
            "enorm": (hidden,),
            "hnorm": (hidden,),
            "eh_proj": (hidden, 2 * hidden),
            "attn_norm": (hidden,),
            "qkv": (self.q_rows + 2 * self.head_dim, hidden),
            "o_proj": (hidden, self.q_rows),
            "moe_norm": (hidden,),
            "gate": (cfg.n_routed_experts, hidden),
            "gate_bias": (cfg.n_routed_experts,),
            "fc1_latent": (latent, hidden),
            "fc2_latent": (hidden, latent),
            "shared_up": (self.shared_width, hidden),
            "shared_down": (hidden, self.shared_width),
            "expert_up": (self.num_local_experts, intermediate, latent),
            "expert_down": (self.num_local_experts, latent, intermediate),
            "final_norm": (hidden,),
        }
        self.w = nn.ParameterDict(
            {
                name: nn.Parameter(
                    torch.empty(
                        shape, dtype=torch.float32 if name == "gate_bias" else torch.bfloat16
                    ),
                    requires_grad=False,
                )
                for name, shape in shapes.items()
            }
        )
        self.shared_head = SharedHead()

    def post_load_weights(self) -> None:
        self.ar_args = allreduce_group_args(self.mapping, _ALLREDUCE)
        self.kv_scale = torch.ones(1, device=self.w["qkv"].device, dtype=torch.float32)

    # Rebuild process-local communication and KV state on a read-only GMS load.
    cache_derived_state = post_load_weights

    def load_checkpoint(self, weights: Mapping) -> set[str]:
        """Load one attention TP shard and one contiguous BF16 expert window."""
        consumed = set()

        def copy(dest: torch.Tensor, key: str, src_slice: slice | tuple | None = None) -> None:
            src = weights[key]
            tensor = src[:] if src_slice is None else src[src_slice]
            if dest.shape != tensor.shape or dest.dtype != tensor.dtype:
                raise ValueError(
                    f"MTP weight {key} has {tensor.shape}/{tensor.dtype}, "
                    f"expected {dest.shape}/{dest.dtype}"
                )
            dest.copy_(tensor, non_blocking=True)
            consumed.add(key)

        w = self.w
        attn, moe = "mtp.layers.0", "mtp.layers.1"
        replicated = {
            "enorm": f"{attn}.enorm.weight",
            "hnorm": f"{attn}.hnorm.weight",
            "eh_proj": f"{attn}.eh_proj.weight",
            "attn_norm": f"{attn}.norm.weight",
            "moe_norm": f"{moe}.norm.weight",
            "gate": f"{moe}.mixer.gate.weight",
            "gate_bias": f"{moe}.mixer.gate.e_score_correction_bias",
            "fc1_latent": f"{moe}.mixer.fc1_latent_proj.weight",
            "fc2_latent": f"{moe}.mixer.fc2_latent_proj.weight",
            "final_norm": f"{moe}.final_layernorm.weight",
        }
        for name, key in replicated.items():
            copy(w[name], key)
        q = slice(self.tp_rank * self.q_rows, (self.tp_rank + 1) * self.q_rows)
        kv = slice(self.kv_rank * self.head_dim, (self.kv_rank + 1) * self.head_dim)
        copy(w["qkv"][: self.q_rows], f"{attn}.mixer.q_proj.weight", q)
        copy(w["qkv"][self.q_rows : self.q_rows + self.head_dim], f"{attn}.mixer.k_proj.weight", kv)
        copy(w["qkv"][-self.head_dim :], f"{attn}.mixer.v_proj.weight", kv)
        copy(w["o_proj"], f"{attn}.mixer.o_proj.weight", (slice(None), q))
        shared = slice(self.tp_rank * self.shared_width, (self.tp_rank + 1) * self.shared_width)
        copy(w["shared_up"], f"{moe}.mixer.shared_experts.up_proj.weight", shared)
        copy(
            w["shared_down"], f"{moe}.mixer.shared_experts.down_proj.weight", (slice(None), shared)
        )
        offset = self.ep_rank * self.num_local_experts
        for i in range(self.num_local_experts):
            expert = f"{moe}.mixer.experts.{offset + i}"
            copy(w["expert_up"][i], f"{expert}.up_proj.weight")
            copy(w["expert_down"][i], f"{expert}.down_proj.weight")
        return consumed

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        embed_tokens: Callable[[torch.Tensor], torch.Tensor],
        attn_metadata: TrtllmAttentionMetadata,
        spec_metadata: SpecMetadata,
        **kwargs,
    ) -> torch.Tensor:
        w = self.w
        eps = self.eps
        if spec_metadata.wants_advanced_draft_sampling:
            # Rejection sampling pads the unused tail of each verify row with -1.
            # The runtime only keeps states through the last accepted position.
            input_ids = input_ids.clamp_min(0)
        emb = flashinfer_rmsnorm(embed_tokens(input_ids), w["enorm"], eps)
        hidden = flashinfer_rmsnorm(hidden_states, w["hnorm"], eps)
        residual = cublas_mm(torch.cat((emb, hidden), dim=-1), w["eh_proj"].t())

        qkv = cublas_mm(flashinfer_rmsnorm(residual, w["attn_norm"], eps), w["qkv"].t())
        attn_out = torch.empty_like(qkv[:, : self.q_rows], memory_format=torch.contiguous_format)
        attn_out = thop_attention(
            q=qkv,
            output=attn_out,
            local_layer_idx=attn_metadata.kv_cache_manager.layer_offsets[self.layer_idx],
            num_heads=self.q_heads,
            num_kv_heads=1,
            head_size=self.head_dim,
            attention_window_size=attn_metadata.max_seq_len,
            kv_scale_orig_quant=self.kv_scale,
            kv_scale_quant_orig=self.kv_scale,
            **attention_step_args(attn_metadata),
            **ATTENTION_CONSTANTS,
        )
        attn_out = cublas_mm(attn_out, w["o_proj"].t())
        attn_out = allreduce(
            attn_out,
            None,
            None,
            None,
            None,
            op=_SUM,
            eps=eps,
            trigger_completion_at_end=True,
            **self.ar_args,
        )
        x, residual = flashinfer_fused_add_rmsnorm(attn_out, residual, w["moe_norm"], eps)

        logits = cublas_mm(x, w["gate"].t(), out_dtype=torch.float32)
        topk_weights, topk_ids = noaux_tc_op(
            logits, w["gate_bias"], 1, 1, self.top_k, self.routed_scale
        )
        latent = cublas_mm(x, w["fc1_latent"].t())
        parts = []
        for index, chunk in enumerate(latent.split(self.moe_token_cap, dim=0)):
            start = index * self.moe_token_cap
            end = start + chunk.shape[0]
            parts.append(
                bf16_moe_relu2(
                    chunk,
                    topk_ids[start:end],
                    topk_weights[start:end],
                    w["expert_up"],
                    w["expert_down"],
                    ep_size=self.ep_size,
                    ep_rank=self.ep_rank,
                    use_fused_finalize=self.use_fused_finalize,
                )
            )
        experts = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        routed = cublas_mm(experts, w["fc2_latent"].t())
        shared = cublas_mm(x, w["shared_up"].t()).relu().square()
        output = routed + cublas_mm(shared, w["shared_down"].t())
        output = allreduce(
            output,
            None,
            None,
            None,
            None,
            op=_SUM,
            eps=eps,
            trigger_completion_at_end=True,
            **self.ar_args,
        )
        normalized, _ = flashinfer_fused_add_rmsnorm(output, residual, w["final_norm"], eps)
        return normalized
