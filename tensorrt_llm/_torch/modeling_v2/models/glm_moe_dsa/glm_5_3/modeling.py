# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 with FP8 latent KV, MTP7 and tensor-parallel MoE on tensor-parallel GB300s."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import (
    mnnvl_allreduce,
    mnnvl_workspace_args,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.speculative import get_spec_worker, should_use_separate_draft_kv_cache

from .attention import PAGE_SIZE, AttentionState, _generation_selection, sparse_attention
from .weights import GlmLayerWeights, load_weights


class Glm53Model(DecoderModel):
    generation_selection = staticmethod(_generation_selection)
    output_projection = None

    def __init__(self, model_config):
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        if not MnnvlMemory.supports_mnnvl():
            raise ValueError("GLM-5.3 SM103 sharded decode requires an MNNVL fabric")
        self.eps = cfg.rms_norm_eps
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16)
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=self.eps, dtype=torch.bfloat16)
        self.layers = nn.ModuleList(
            GlmLayerWeights(model_config, i, self.output_projection) for i in range(79)
        )
        self.runner = None

    def prepare(self):
        cfg = self.model_config.pretrained_config
        device = self.norm.weight.device
        max_rows = self.model_config.max_num_tokens
        rope = getattr(cfg, "rope_parameters", None) or {}
        # Reserve one FP8 KV page for the cache manager's MTP7 draft and rollback.
        self.attention = AttentionState(
            rope.get("rope_theta", getattr(cfg, "rope_theta", 8000000)),
            cfg.max_position_embeddings + PAGE_SIZE,
            max_rows,
            device,
            cfg.num_attention_heads // self.model_config.mapping.tp_size,
            self.generation_selection,
        )
        self.communication = mnnvl_workspace_args(
            self.model_config.mapping,
            max_rows=max_rows,
            hidden=cfg.hidden_size,
            dtype=torch.bfloat16,
        )
        self.prepare_layer_rope()

    def prepare_layer_rope(self):
        for i, layer in enumerate(self.layers):
            nxt = self.layers[i + 1].input_layernorm if i < 77 else self.norm
            object.__setattr__(layer, "next_layer_layernorm", nxt)
            mqa = layer.self_attn.mqa
            mqa.rotary_cos_sin = self.attention.mla_rope
            if mqa.indexer is not None:
                mqa.indexer.rotary_emb = SimpleNamespace(
                    is_neox=False, rotary_cos_sin=self.attention.indexer_rope
                )

    def layer(self, i, x, residual, position_ids, md, next_norm, all_rank_num_tokens=None):
        layer = self.layers[i]
        partial = sparse_attention(i, layer, x, position_ids, md, self.attention)
        x, residual = mnnvl_allreduce(
            partial, residual, layer.post_attention_layernorm.weight, self.eps, **self.communication
        )
        return mnnvl_allreduce(
            layer.mlp(x), residual, next_norm.weight, self.eps, **self.communication
        )

    def forward(
        self,
        attn_metadata,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        spec_metadata=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("GLM-5.3 requires exactly one of input_ids and inputs_embeds")
        residual = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        residual = residual[: attn_metadata.num_tokens]
        x = flashinfer_rmsnorm(residual, self.layers[0].input_layernorm.weight, self.eps)
        fused = self.runner is not None and self.runner.begin(x, attn_metadata, spec_metadata)
        for i, layer in enumerate(self.layers):
            if i == 78:
                break
            if fused and i >= 3:
                x, residual = self.runner.forward(
                    i, position_ids, x, attn_metadata, residual, spec_metadata
                )
            else:
                x, residual = self.layer(
                    i, x, residual, position_ids, attn_metadata, layer.next_layer_layernorm
                )
                if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                    spec_metadata.maybe_capture_hidden_states(i, x, residual)
        return x


class MtpLayer:
    def __init__(self, core, logits_processor):
        self.core = core
        self.logits_processor = logits_processor

    def __call__(
        self,
        *,
        embed_tokens,
        input_ids,
        hidden_states,
        position_ids,
        attn_metadata,
        spec_metadata=None,
        **kwargs,
    ):
        core = self.core
        layer = core.layers[78]
        n = attn_metadata.num_tokens
        embedding = flashinfer_rmsnorm(embed_tokens(input_ids[:n]), layer.enorm.weight, core.eps)
        hidden = flashinfer_rmsnorm(hidden_states[:n], layer.hnorm.weight, core.eps)
        residual = F.linear(torch.cat((embedding, hidden), dim=-1), layer.eh_proj.weight)
        x = flashinfer_rmsnorm(residual, layer.input_layernorm.weight, core.eps)
        _, residual = core.layer(
            78,
            x,
            residual,
            position_ids,
            attn_metadata,
            layer.shared_head_norm,
            all_rank_num_tokens=kwargs.get("all_rank_num_tokens"),
        )
        if spec_metadata is not None and spec_metadata.is_layer_capture(0):
            spec_metadata.maybe_capture_hidden_states(0, residual, None)
        return residual

    def shared_head(self, hidden_states, lm_head, attn_metadata, return_context_logits):
        layer = self.core.layers[78]
        normalized = flashinfer_rmsnorm(hidden_states, layer.shared_head_norm.weight, self.core.eps)
        return self.logits_processor(normalized, lm_head, attn_metadata, return_context_logits)


class Glm53ForCausalLM(DecoderModelForCausalLM[Glm53Model, PretrainedConfig]):
    spec_decode_fast_paths = False
    model_cls = Glm53Model
    mtp_cls = MtpLayer

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config=None):
        return "V2"

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config=None):
        return "PYTHON"

    def __init__(self, model_config: ModelConfig):
        cfg = model_config.pretrained_config
        super().__init__(
            self.model_cls(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.spec_config = model_config.spec_config
        self.use_separate_draft_kv_cache = should_use_separate_draft_kv_cache(self.spec_config)
        self.draft_model = SimpleNamespace(
            mtp_layers=[self.mtp_cls(self.model, self.logits_processor)],
            embed_tokens=self.model.embed_tokens,
            lm_head=self.lm_head,
            logits_processor=self.logits_processor,
        )
        self.spec_worker = get_spec_worker(
            self.spec_config,
            model_config,
            model_config.mapping,
            use_separate_draft_kv_cache=self.use_separate_draft_kv_cache,
        )
        self.spec_worker.set_draft_model(self.draft_model)

    def load_weights(self, weights, *args, **kwargs):
        load_weights(self, weights)

    def cache_derived_state(self):
        self.model.prepare()

    def forward(
        self,
        attn_metadata,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        return_context_logits=False,
        spec_metadata=None,
        resource_manager=None,
        **kwargs,
    ):
        hidden = self.model(attn_metadata, input_ids, position_ids, inputs_embeds, spec_metadata)
        if spec_metadata is None:
            return self.logits_processor(hidden, self.lm_head, attn_metadata, return_context_logits)
        if spec_metadata.is_layer_capture(-1):
            spec_metadata.maybe_capture_hidden_states(-1, hidden, None)
        logits = self.spec_worker.target_logits(
            hidden[spec_metadata.gather_ids],
            self.lm_head,
            self.logits_processor,
            attn_metadata,
            spec_metadata,
            self.draft_model,
        )
        ids = input_ids if input_ids is not None else kwargs["orig_input_ids"]
        n = attn_metadata.num_tokens
        return self.spec_worker(
            input_ids=ids[:n],
            position_ids=position_ids[..., :n],
            hidden_states=hidden,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=resource_manager,
        )

    def set_guided_decoder(self, guided_decoder):
        return self.spec_worker.set_guided_decoder(guided_decoder)
