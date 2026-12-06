# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 with replicated attention and sixteen expert-parallel GB300 ranks."""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2 import disable_v2_by_default
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.utils import create_lm_head_tp_mapping
from tensorrt_llm._utils import mpi_disabled

from ..glm_5_3.modeling import Glm53ForCausalLM, Glm53Model, MtpLayer
from .attention import AttentionState, sparse_attention
from .projection import Glm53Dep16OutputProjection


class Glm53Dep16Model(Glm53Model):
    output_projection = Glm53Dep16OutputProjection

    def prepare(self):
        cfg, mapping = self.model_config.pretrained_config, self.model_config.mapping
        rope = getattr(cfg, "rope_parameters", None) or {}
        self.attention = AttentionState(
            rope.get("rope_theta", getattr(cfg, "rope_theta", 8000000)),
            cfg.max_position_embeddings + 64,
            self.model_config.max_num_tokens,
            self.norm.weight.device,
            cfg.num_attention_heads,
        )
        self.dp_group = mapping.tp_group
        self.dp_process_group = mapping.tp_group_pg.boxed() if mpi_disabled() else None
        self.prepare_layer_rope()

    def layer(self, i, x, residual, position_ids, md, next_norm, all_rank_num_tokens=None):
        layer = self.layers[i]
        attn_out = sparse_attention(i, layer, x, position_ids, md, self.attention)
        x, residual = flashinfer_fused_add_rmsnorm(
            attn_out, residual, layer.post_attention_layernorm.weight, self.eps
        )
        if i < self.model_config.pretrained_config.first_k_dense_replace:
            out = layer.mlp(x)
        else:
            # On draft steps 1..K the worker supplies the per-rank one-row-per-request
            # counts. The target metadata still describes the verification batches.
            counts = md.all_rank_num_tokens if all_rank_num_tokens is None else all_rank_num_tokens
            rows = x.size(0)
            if len(counts) != len(self.dp_group) or max(counts) < rows:
                raise ValueError("invalid DEP16 per-rank token counts")
            pad = max(counts) - rows
            padded = F.pad(x, (0, 0, 0, pad)) if pad else x
            group, pg = self.dp_group, self.dp_process_group
            gathered = allgather(padded, None, group, pg)
            mlp = layer.mlp
            logits = cublas_mm(gathered.contiguous(), mlp.gate.weight.t(), out_dtype=torch.float32)
            partial = mlp.experts(gathered, logits, mlp.gate.e_score_correction_bias)
            out = reducescatter(partial, None, group, pg)[:rows] + mlp.shared_experts(x)
        return flashinfer_fused_add_rmsnorm(out, residual, next_norm.weight, self.eps)


class _DraftHead:
    def __init__(self, core):
        self.core = core
        self.mapping_lm_head_tp = None

    def _normalized(self, hidden, md, return_context_logits):
        if not return_context_logits:
            rows = md.seq_lens_cuda[: md.num_seqs].long().cumsum(0) - 1
            hidden = hidden.index_select(0, rows)
        layer = self.core.layers[-1]
        return flashinfer_rmsnorm(hidden, layer.shared_head_norm.weight, self.core.eps)

    def forward_local_full_vocab(self, hidden, lm_head, md, return_context_logits):
        return lm_head(self._normalized(hidden, md, return_context_logits))

    def __call__(self, hidden, lm_head, md, return_context_logits):
        x = self._normalized(hidden, md, return_context_logits)
        mapping = self.core.model_config.mapping
        if not mapping.enable_lm_head_tp_in_adp:
            return lm_head(x)
        self.mapping_lm_head_tp = group = create_lm_head_tp_mapping(mapping, x.shape[0])
        if group.tp_size > 1:
            pg = group.tp_group_pg.boxed() if mpi_disabled() else None
            x = allgather(x, None, group.tp_group, pg)
        return lm_head(x, mapping_lm_head_tp=group, is_spec_decoding_head=True)


class _Dep16Mtp(MtpLayer):
    def __init__(self, core, logits_processor):
        super().__init__(core, logits_processor)
        self.shared_head = _DraftHead(core)


@disable_v2_by_default
class ModelingV2Glm53Nvfp4Sm103Dep16(Glm53ForCausalLM):
    model_cls = Glm53Dep16Model
    mtp_cls = _Dep16Mtp
