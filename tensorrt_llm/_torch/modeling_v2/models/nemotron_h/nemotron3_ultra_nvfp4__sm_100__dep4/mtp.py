# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The embedded BF16 attention and latent-MoE next-token predictor."""

import os
from collections.abc import Callable, Mapping

import torch
from torch import nn

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.distributed import allgather as allgather_payloads
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm.dual_rmsnorm_concat import (
    dual_rmsnorm_concat,
)
from tensorrt_llm._torch.speculative.interface import SpecMetadata
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.logger import logger

from ..adp_moe_config import moe_token_cap
from ..attention import ATTENTION_CONSTANTS, attention_step_args
from ..checkpoint import rms_norm_epsilon
from ..ops.moe.bf16_moe_relu2 import bf16_moe_relu2
from .exchange import exchange_policy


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
    """Run one prediction step of the runtime's linear draft."""

    # The rank agreement includes both the layer's opt-in and the worker override.
    row_pick_resolved_at_load = True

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
        self.q_heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.q_rows = self.q_heads * self.head_dim
        self.kv_rows = self.kv_heads * self.head_dim
        self.shared_width = cfg.moe_shared_expert_intermediate_size
        self.ep_size = mapping.moe_ep_size
        self.ep_rank = mapping.moe_ep_rank
        self.moe_token_cap = moe_token_cap(model_config)
        self.use_fused_finalize = not model_config.moe_disable_finalize_fusion
        self.num_local_experts = cfg.n_routed_experts // self.ep_size
        self.top_k = cfg.num_experts_per_tok
        self.routed_scale = float(cfg.routed_scaling_factor)
        self.mapping = mapping
        policy = exchange_policy(model_config)
        self.compact_moe = policy.compact
        self.supports_pick_rows = policy.pick_rows
        self.use_pdl = get_env_enable_pdl()
        # Off by default. Enable before loading to combine the two input norms
        # for aligned BF16 batches on SM100.
        self.input_fusion = os.environ.get("TRTLLM_ULTRA_MTP_INPUT_FUSION", "0") == "1"
        logger.info(f"Ultra Modeling V2 MTP input_fusion={self.input_fusion}")
        latent, intermediate = cfg.moe_latent_size, cfg.moe_intermediate_size

        shapes = {
            "enorm": (hidden,),
            "hnorm": (hidden,),
            "eh_proj": (hidden, 2 * hidden),
            "attn_norm": (hidden,),
            "qkv": (self.q_rows + 2 * self.kv_rows, hidden),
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
        self.dp_group = list(self.mapping.tp_group)
        self.dp_process_group = self.mapping.tp_group_pg.boxed() if mpi_disabled() else None
        self.kv_scale = torch.ones(1, device=self.w["qkv"].device, dtype=torch.float32)

    # Cached post-transform loads still need the process group and KV scale.
    cache_derived_state = post_load_weights

    def load_checkpoint(self, weights: Mapping) -> set[str]:
        """Load replicated attention and shared weights plus this rank's BF16 experts."""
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
        copy(w["qkv"][: self.q_rows], f"{attn}.mixer.q_proj.weight")
        copy(w["qkv"][self.q_rows : self.q_rows + self.kv_rows], f"{attn}.mixer.k_proj.weight")
        copy(w["qkv"][-self.kv_rows :], f"{attn}.mixer.v_proj.weight")
        copy(w["o_proj"], f"{attn}.mixer.o_proj.weight")
        copy(w["shared_up"], f"{moe}.mixer.shared_experts.up_proj.weight")
        copy(w["shared_down"], f"{moe}.mixer.shared_experts.down_proj.weight")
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
        all_rank_num_tokens: list[int] | None = None,
        pick_rows: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Write every input row's draft KV, then finish only ``pick_rows`` if supplied.

        ``pick_rows`` contains device int64 row indices. With a pick, the worker
        supplies per-rank selected-row counts in ``all_rank_num_tokens``; these
        apply only to the post-attention MoE collectives.
        """
        w = self.w
        eps = self.eps
        if spec_metadata.wants_advanced_draft_sampling:
            # Rejection sampling pads the unused tail of each verify row with -1.
            # The runtime only keeps states through the last accepted position.
            input_ids = input_ids.clamp_min(0)
        emb = embed_tokens(input_ids)
        eh_input = dual_rmsnorm_concat(
            emb,
            hidden_states,
            w["enorm"],
            w["hnorm"],
            eps,
            use_pdl=self.use_pdl,
            enable_fusion=self.input_fusion,
            allow_fallback=True,
        )
        residual = cublas_mm(eh_input, w["eh_proj"].t())

        attn_input = flashinfer_rmsnorm(residual, w["attn_norm"], eps)
        qkv = cublas_mm(attn_input, w["qkv"].t())
        attn_out = torch.empty_like(qkv[:, : self.q_rows], memory_format=torch.contiguous_format)
        attn_out = thop_attention(
            q=qkv,
            output=attn_out,
            local_layer_idx=attn_metadata.kv_cache_manager.layer_offsets[self.layer_idx],
            num_heads=self.q_heads,
            num_kv_heads=self.kv_heads,
            head_size=self.head_dim,
            attention_window_size=attn_metadata.max_seq_len,
            kv_scale_orig_quant=self.kv_scale,
            kv_scale_quant_orig=self.kv_scale,
            **attention_step_args(attn_metadata),
            **ATTENTION_CONSTANTS,
        )
        if pick_rows is not None:
            attn_out = attn_out[pick_rows]
            residual = residual[pick_rows]
        attn_out = cublas_mm(attn_out, w["o_proj"].t())
        x, residual = flashinfer_fused_add_rmsnorm(attn_out, residual, w["moe_norm"], eps)

        rows = x.shape[0]
        if all_rank_num_tokens is None or len(all_rank_num_tokens) != self.mapping.world_size:
            raise ValueError("MTP attention DP requires one draft row count per rank")
        counts = [int(n) for n in all_rank_num_tokens]
        padding = max(counts) - rows
        if padding < 0:
            raise ValueError(f"MTP draft rows {rows} exceed the rank counts {counts}")
        padded = nn.functional.pad(x, (0, 0, 0, padding)) if padding else x
        if self.compact_moe:
            logits = cublas_mm(padded, w["gate"].t(), out_dtype=torch.float32)
            weights, ids = noaux_tc_op(logits, w["gate_bias"], 1, 1, self.top_k, self.routed_scale)
            latent = cublas_mm(padded, w["fc1_latent"].t())
            gathered, gathered_ids, gathered_weights = allgather_payloads(
                [latent.contiguous(), ids.contiguous(), weights.contiguous()], self.mapping, dim=0
            )
        else:
            gathered = allgather(padded.contiguous(), None, self.dp_group, self.dp_process_group)
        parts = []
        for index, chunk in enumerate(gathered.split(self.moe_token_cap, dim=0)):
            if self.compact_moe:
                start = index * self.moe_token_cap
                latent = chunk
                topk_ids = gathered_ids[start : start + chunk.shape[0]]
                topk_weights = gathered_weights[start : start + chunk.shape[0]]
            else:
                logits = cublas_mm(chunk, w["gate"].t(), out_dtype=torch.float32)
                topk_weights, topk_ids = noaux_tc_op(
                    logits, w["gate_bias"], 1, 1, self.top_k, self.routed_scale
                )
                latent = cublas_mm(chunk, w["fc1_latent"].t())
            parts.append(
                bf16_moe_relu2(
                    latent,
                    topk_ids,
                    topk_weights,
                    w["expert_up"],
                    w["expert_down"],
                    ep_size=self.ep_size,
                    ep_rank=self.ep_rank,
                    use_fused_finalize=self.use_fused_finalize,
                )
            )
        contributions = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        experts = reducescatter(contributions, None, self.dp_group, self.dp_process_group)[:rows]
        routed = cublas_mm(experts, w["fc2_latent"].t())
        shared = cublas_mm(x, w["shared_up"].t()).relu().square()
        output = routed + cublas_mm(shared, w["shared_down"].t())
        normalized, _ = flashinfer_fused_add_rmsnorm(output, residual, w["final_norm"], eps)
        return normalized
