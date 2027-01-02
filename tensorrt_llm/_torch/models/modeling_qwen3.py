# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import copy
import json
import os
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from transformers import Qwen3Config

from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.mapping import Mapping

from ..attention.attention import (maybe_allgather_for_helix_cp,
                                   maybe_slice_for_helix_cp)
from ..attention.backends import AttentionMetadata, TrtllmAttentionMetadata
from ..attention.backends.fmha.last_query import LastQueryAttention
from ..attention.backends.interface import PositionalEmbeddingParams, RopeParams
from ..attention.qk_norm_attention import QKNormRoPEAttention
from ..distributed import AllReduceParams
from ..model_config import ModelConfig
from ..modules.decoder_layer import DecoderLayer
from ..modules.embedding import Embedding
from ..modules.gated_mlp import GatedMLP
from ..modules.linear import Linear, TensorParallelMode
from ..modules.rms_norm import RMSNorm
from ..pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from ..speculative import SpecMetadata
from ..speculative.kept_rows import gather_rows2
from ..utils import is_torch_compiling
from ._qwen3_prefill import prefill_mlp, project_output, project_qkv
from .modeling_speculative import SpecDecOneEngineForCausalLM
from .modeling_utils import (DecoderModel, DecoderModelForCausalLM,
                             register_auto_model)


class Qwen3Attention(QKNormRoPEAttention):

    def __init__(
        self,
        model_config: ModelConfig[Qwen3Config],
        layer_idx: Optional[int] = None,
        fuse_qk_norm_rope: bool = True,
        attn_output_gate: bool = False,
        use_gemma_rms_norm: bool = False,
        disable_deep_gemm: bool = False,
        reduce_output: bool = True,
        mapping_with_cp: Optional[Mapping] = None,
        use_gqa_decode_fmha: bool = False,
        fp8_output_gate: bool = False,
        context_fmha_head_dim_per_stage_kv: int = 0,
        context_last_rows_only: bool = False,
    ):
        config = model_config.pretrained_config
        self.pretrained_config = config
        self.attn_output_gate = attn_output_gate

        if getattr(config, "rope_scaling", None) is not None:
            if "type" in config.rope_scaling:
                pos_type = config.rope_scaling["type"]
            elif "rope_type" in config.rope_scaling:
                pos_type = config.rope_scaling["rope_type"]
            else:
                raise ValueError(
                    "rope_scaling must have type or rope_type field")
            pos_embd_params = PositionalEmbeddingParams(
                type=PositionEmbeddingType.from_string(pos_type),
                rope=RopeParams.from_config(config),
                mrope_section=config.rope_scaling.get("mrope_section", None),
                mrope_interleaved=config.rope_scaling.get(
                    "mrope_interleaved", False))
            # Interleaved mRoPE is now supported by the fused qk_norm_rope kernel
            # (use_mrope path), so it no longer forces the unfused RoPE path.
        else:
            pos_embd_params = PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gpt_neox,
                rope=RopeParams.from_config(config),
            )

        super().__init__(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            max_position_embeddings=config.max_position_embeddings,
            bias=getattr(config, "attention_bias", None),
            pos_embd_params=pos_embd_params,
            fuse_qk_norm_rope=fuse_qk_norm_rope,
            layer_idx=layer_idx,
            rope_fusion=not getattr(config, 'disable_fuse_rope', False),
            dtype=config.torch_dtype,
            dense_bias=getattr(config, "attention_bias", None),
            config=model_config,
            attn_output_gate=self.attn_output_gate,
            use_gemma_rms_norm=use_gemma_rms_norm,
            disable_deep_gemm=disable_deep_gemm,
            reduce_output=reduce_output,
            mapping_with_cp=mapping_with_cp,
            use_gqa_decode_fmha=use_gqa_decode_fmha,
            fp8_output_gate=fp8_output_gate,
            context_fmha_head_dim_per_stage_kv=
            context_fmha_head_dim_per_stage_kv,
            context_last_rows_only=context_last_rows_only,
        )

        self.last_query: Optional[LastQueryAttention] = None

    def forward_chunked(self, hidden_states: torch.Tensor,
                        residual: torch.Tensor, position_ids: torch.Tensor,
                        metadata: TrtllmAttentionMetadata,
                        unfinished: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Append the unfinished prefix and run attention for the decode suffix."""
        assert self.last_query is not None
        qkv = project_qkv(self, hidden_states, metadata.num_ctx_tokens)
        qkv, _, _ = self.apply_qk_norm_rope(qkv, position_ids)
        output, residual = self.last_query.forward(self.attn, metadata, qkv,
                                                   residual, unfinished)
        if not output.shape[0]:
            return hidden_states[:0], residual
        return project_output(self, output, metadata.num_tokens), residual


class Qwen3DecoderLayer(DecoderLayer):

    def __init__(
        self,
        model_config: ModelConfig[Qwen3Config],
        layer_idx: int,
        mapping_with_cp: Optional[Mapping] = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        config = model_config.pretrained_config
        self.mapping = model_config.mapping
        self.mapping_with_cp = mapping_with_cp
        self.enable_attention_dp = self.mapping.enable_attention_dp

        # When enable_attention_dp is True, TP reduction is skipped since each DP rank
        # works on different batch elements. However, with CP > 1, attention is split
        # across CP ranks for the SAME batch element, so reduction is still needed
        # within the CP group.
        needs_tp_reduce = not self.enable_attention_dp and self.mapping.tp_size > 1
        needs_cp_reduce = mapping_with_cp is not None and mapping_with_cp.has_cp_helix(
        )
        self.self_attn = Qwen3Attention(
            model_config,
            layer_idx=layer_idx,
            mapping_with_cp=mapping_with_cp,
            reduce_output=needs_tp_reduce or needs_cp_reduce,
        )

        self.mlp = GatedMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            bias=config.mlp_bias if hasattr(config, "mlp_bias") else False,
            dtype=config.torch_dtype,
            overridden_tp_size=1 if self.enable_attention_dp else None,
            config=model_config,
            layer_idx=layer_idx,
        )

        self.input_layernorm = RMSNorm(hidden_size=config.hidden_size,
                                       eps=config.rms_norm_eps,
                                       dtype=config.torch_dtype)
        self.post_attention_layernorm = RMSNorm(hidden_size=config.hidden_size,
                                                eps=config.rms_norm_eps,
                                                dtype=config.torch_dtype)

        # Attention allreduce: needed unless tp_size==1 or attention_dp
        # without CP. With helix CP, attention ranks process the SAME batch
        # element, so all-reduce across CP ranks is still required.
        has_cp = mapping_with_cp is not None and mapping_with_cp.cp_size > 1
        can_skip_attn_for_dp = self.enable_attention_dp and not has_cp
        self.disable_attn_allreduce = (self.mapping.tp_size == 1
                                       or can_skip_attn_for_dp)

        # MLP allreduce: when enable_attention_dp, MLP uses
        # overridden_tp_size=1 (data-parallel), so no all-reduce is needed.
        self.disable_mlp_allreduce = (self.mapping.tp_size == 1
                                      or self.enable_attention_dp)

    def forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        residual: Optional[torch.Tensor],
        spec_metadata: Optional[SpecMetadata] = None,
        mrope_config: Optional[dict] = None,
        deepstack_embeds: Optional[list[torch.Tensor]] = None,
        num_unfinished: Optional[int] = None,
        **kwargs,
    ) -> torch.Tensor:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)

        # None keeps all rows. Zero keeps the last row of every request.
        # A finishing prompt needs context attention to preserve BF16 rounding.
        if num_unfinished and num_unfinished == attn_metadata.num_contexts:
            hidden_states, residual = self.self_attn.forward_chunked(
                hidden_states, residual, position_ids, attn_metadata,
                num_unfinished)
            if hidden_states.shape[0] == 0:
                return hidden_states, residual
        else:
            # Self Attention
            hidden_states = self.self_attn(
                position_ids=position_ids,
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                all_reduce_params=AllReduceParams(
                    enable_allreduce=not self.disable_attn_allreduce),
                mrope_config=mrope_config,
                **kwargs,
            )
            residual = maybe_slice_for_helix_cp(residual, attn_metadata,
                                                self.mapping_with_cp,
                                                self.layer_idx)

            if num_unfinished is not None:
                # Attention has written all keys and values. Keep the same
                # packed rows from the attention output and the residual.
                if attn_metadata.num_contexts - num_unfinished == 1:
                    # The finishing prompt ends just before the one-token decode rows.
                    start = num_unfinished - attn_metadata.num_seqs
                    hidden_states = hidden_states[start:]
                    residual = residual[start:]
                else:
                    rows = attn_metadata.seq_lens_cuda.cumsum(
                        0, dtype=torch.long) - 1
                    hidden_states, residual = gather_rows2(
                        hidden_states, residual, rows[num_unfinished:])

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual)
        if num_unfinished is not None:
            # The wrapper restricts compaction to a single rank without LoRA,
            # speculative decoding or deep stack embeddings.
            hidden_states = prefill_mlp(self.mlp, self.self_attn, hidden_states,
                                        attn_metadata, **kwargs)
            return hidden_states, residual
        hidden_states = self.mlp(
            hidden_states,
            all_rank_num_tokens=attn_metadata.all_rank_num_tokens,
            final_all_reduce_params=AllReduceParams(
                enable_allreduce=not self.disable_mlp_allreduce),
            cutlass_min_latency_mode=False,
            **kwargs,
        )
        if deepstack_embeds is not None and self.layer_idx in range(
                len(deepstack_embeds)):
            residual = residual + deepstack_embeds[self.layer_idx]

        if spec_metadata is not None:
            spec_metadata.maybe_capture_hidden_states(self.layer_idx,
                                                      hidden_states, residual)

        return hidden_states, residual


class Qwen3Model(DecoderModel):

    def __init__(self,
                 model_config: ModelConfig[Qwen3Config],
                 mapping_with_cp: Optional[Mapping] = None):
        super().__init__(model_config)
        config = self.model_config
        self.mapping_with_cp = mapping_with_cp

        # Under attention DP each rank embeds its own tokens, so the embedding
        # is replicated like the attention-DP lm_head it may be tied to.
        if config.mapping.enable_attention_dp and not config.mapping.enable_lm_head_tp_in_adp:
            self.embed_tokens = Embedding(
                config.pretrained_config.vocab_size,
                config.pretrained_config.hidden_size,
                dtype=config.pretrained_config.torch_dtype,
            )
        else:
            self.embed_tokens = Embedding(
                config.pretrained_config.vocab_size,
                config.pretrained_config.hidden_size,
                dtype=config.pretrained_config.torch_dtype,
                mapping=config.mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                gather_output=True,
                allreduce_strategy=config.allreduce_strategy,
            )
        self.layers = nn.ModuleList([
            Qwen3DecoderLayer(
                model_config,
                layer_idx,
                mapping_with_cp=mapping_with_cp,
            ) for layer_idx in range(config.pretrained_config.num_hidden_layers)
        ])
        self.norm = RMSNorm(
            hidden_size=config.pretrained_config.hidden_size,
            eps=config.pretrained_config.rms_norm_eps,
            dtype=config.pretrained_config.torch_dtype,
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        mrope_config: Optional[dict] = None,
        # args for deepstack
        deepstack_embeds: Optional[list[torch.Tensor]] = None,
        num_unfinished: Optional[int] = None,
        prefill_graph_prefix: bool = False,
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
        select_last = prefill_graph_prefix or num_unfinished is not None
        last = self.layers[-1] if select_last else None
        for decoder_layer in self.layers:
            if decoder_layer is last:
                if prefill_graph_prefix:
                    # All graph buckets share one output sliced along dim 0.
                    # Keep each state contiguous for the eager final layer.
                    return torch.cat((hidden_states, residual),
                                     dim=0).view(hidden_states.shape[0], -1)
                kwargs["num_unfinished"] = num_unfinished
            hidden_states, residual = decoder_layer(
                position_ids=position_ids,
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                residual=residual,
                spec_metadata=spec_metadata,
                mrope_config=mrope_config,
                deepstack_embeds=deepstack_embeds,
                **kwargs,
            )

        if num_unfinished and hidden_states.shape[0] == 0:
            return hidden_states
        hidden_states, _ = self.norm(hidden_states, residual)
        hidden_states = maybe_allgather_for_helix_cp(hidden_states,
                                                     attn_metadata,
                                                     self.mapping_with_cp)
        return hidden_states


@register_auto_model("Qwen3ForCausalLM")
class Qwen3ForCausalLM(SpecDecOneEngineForCausalLM[Qwen3Model, Qwen3Config]):
    supports_prompt_embeds = True

    def __init__(
        self,
        model_config: ModelConfig[Qwen3Config],
    ):
        self.mapping_with_cp = None
        # When helix CP is enabled, CP is relevant only for the attention layer.
        # For other layers (e.g., MLP), CP ranks are repurposed to TP. We save
        # the original mapping with CP, repurpose CP to TP for model construction,
        # and restore the original mapping afterward.
        if model_config.mapping.has_cp_helix():
            self.mapping_with_cp = copy.deepcopy(model_config.mapping)
            model_config._frozen = False
            model_config.mapping = model_config.mapping.repurpose_helix_cp_to_tp(
            )
            model_config._frozen = True

        super().__init__(
            Qwen3Model(model_config, mapping_with_cp=self.mapping_with_cp),
            model_config,
        )

        # Restore the original mapping with CP after model construction.
        if self.mapping_with_cp is not None:
            model_config._frozen = False
            model_config.mapping = self.mapping_with_cp
            model_config._frozen = True

        self._last_rows_enabled = (
            os.environ.get("TRTLLM_QWEN3_LAST_ROWS") == "1"
            and type(self) is Qwen3ForCausalLM
            and model_config.pretrained_config.model_type == "qwen3"
            and model_config.mapping.world_size == 1
            and not model_config.mapping.enable_attention_dp
            and model_config.torch_dtype == torch.bfloat16
            and model_config.lora_config is None
            and model_config.kv_cache_compression_config is None
            and model_config.sparse_attention_config is None
            and not model_config.quant_config_dict
            and model_config.quant_config.quant_algo is None
            and model_config.quant_config.kv_cache_quant_algo is None
            and self.spec_config is None and self.spec_worker is None
            and self.model.layers[-1].self_attn.attn_backend == "TRTLLM"
            and (get_sm_version() == 90 or is_blackwell_datacenter()))

        # Capture and replay must always use the same decoder boundary,
        # including batches that need every logit or cannot use the KV path.
        self._split_prefill_graph = (self._last_rows_enabled
                                     and len(self.model.layers) > 1
                                     and model_config.pretrained_config.head_dim
                                     == 128)

        if self._last_rows_enabled:
            self.model.layers[-1].self_attn.last_query = LastQueryAttention()

    @property
    def needs_context_requests(self) -> bool:
        return self._last_rows_enabled

    def _unfinished_prefix(self, metadata: TrtllmAttentionMetadata,
                           requests) -> int:
        """Only skip scheduler-confirmed non-final chunks in packed order."""
        if not requests or len(requests) != metadata.num_contexts:
            return 0
        attn = self.model.layers[-1].self_attn
        if (attn.last_query is None or not attn.fuse_qk_norm_rope
                or attn._forward_hooks or attn._forward_pre_hooks
                or nn.modules.module._global_forward_hooks
                or nn.modules.module._global_forward_pre_hooks
                or attn.attn_output_gate or attn.sparse_params is not None
                or attn.sparse_attn_hooks is not None
                or attn.attention_chunk_size is not None
                or not attn.last_query.prepare(attn.attn, metadata)):
            return 0
        # ScheduledRequests packs unfinished contexts, final contexts, then decodes.
        # Verify the host-side descriptors before touching any cache state.
        count = 0
        cached = metadata.kv_cache_params.num_cached_tokens_per_seq
        if (metadata.request_ids is None
                or len(metadata.request_ids) < len(requests) or cached is None
                or len(cached) < len(requests) or metadata.seq_lens is None
                or not metadata.seq_lens.is_cpu
                or metadata.seq_lens.numel() != metadata.num_seqs):
            return 0
        sizes = metadata.seq_lens.tolist()
        if (min(sizes) < 1 or sum(sizes) != metadata.num_tokens
                or any(size != 1 for size in sizes[len(requests):])):
            return 0
        for i, req in enumerate(requests):
            if (req.is_dummy or req.py_return_context_logits
                    or req.py_request_id != metadata.request_ids[i]
                    or req.context_chunk_size != sizes[i]
                    or req.context_current_position != cached[i]):
                return 0
            if not req.is_last_context_chunk:
                if i != count:
                    return 0
                count += 1
        return count

    @staticmethod
    def _can_select_last_rows(metadata: AttentionMetadata,
                              trim_padding: bool = False) -> bool:
        # Keep one row per request. Each generation request must have
        # one token in a batch that also contains context requests.
        return (isinstance(metadata, TrtllmAttentionMetadata)
                and metadata.num_contexts > 0
                and metadata.num_tokens > metadata.num_seqs
                and metadata.num_tokens - metadata.num_ctx_tokens
                == metadata.num_generations and metadata.beam_width == 1
                and not metadata.use_spec_decoding
                and not metadata.is_cuda_graph
                and (metadata.padded_num_tokens is None or trim_padding)
                and metadata.multi_item_part_lens is None
                and not metadata.is_cross
                and getattr(metadata, "csa2_remote_tail_mode", None) is None)

    def _forward_prefill_tail(
        self,
        pair: torch.Tensor,
        attn_metadata: AttentionMetadata,
        position_ids: Optional[torch.Tensor],
        last_rows_only: bool,
        unfinished: int,
        **kwargs,
    ) -> torch.Tensor:
        """Run the last layer outside capture with this step's unpadded inputs."""
        n = attn_metadata.num_tokens
        hidden, residual = pair.view(2, pair.shape[0], -1).unbind()
        hidden, residual = self.model.layers[-1](
            position_ids=position_ids[..., :n]
            if position_ids is not None else None,
            hidden_states=hidden[:n],
            residual=residual[:n],
            attn_metadata=attn_metadata,
            num_unfinished=unfinished if last_rows_only else None,
            **kwargs,
        )
        if unfinished and not hidden.shape[0]:
            return hidden
        return self.model.norm(hidden, residual)[0]

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.LongTensor | None = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: bool = False,
        spec_metadata: Optional[SpecMetadata] = None,
        resource_manager=None,
        **kwargs,
    ) -> torch.Tensor:
        # Keep the capture boundary fixed. Only the eager tail uses the
        # scheduler's current request order and chunk decisions.
        kwargs.pop("num_unfinished", None)
        kwargs.pop("prefill_graph_prefix", None)
        enabled = self._last_rows_enabled or self._split_prefill_graph
        requests = kwargs.pop("context_requests", None) if enabled else None
        eager = (enabled and not is_torch_compiling()
                 and not torch.compiler.is_compiling())
        in_graph = eager and is_in_breakable_cuda_graph()
        graph = in_graph and self._split_prefill_graph
        compact = (
            self._last_rows_enabled and eager and (not in_graph or graph)
            and torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled("cuda")
            and not return_context_logits and spec_metadata is None
            and self._can_select_last_rows(attn_metadata, trim_padding=graph)
            and inputs_embeds is None and input_ids is not None
            and input_ids.shape[0] == (attn_metadata.padded_num_tokens
                                       or attn_metadata.num_tokens)
            and all(value is None or key in ("is_dummy", "multimodal_params")
                    for key, value in kwargs.items()))
        if not graph and not compact:
            return super().forward(attn_metadata, input_ids, position_ids,
                                   inputs_embeds, return_context_logits,
                                   spec_metadata, resource_manager, **kwargs)

        unfinished = 0
        if compact and requests and position_ids is not None and not kwargs.get(
                "is_dummy"):
            unfinished = self._unfinished_prefix(attn_metadata, requests)
        if graph:
            pair = self.model(input_ids=input_ids,
                              position_ids=position_ids,
                              inputs_embeds=inputs_embeds,
                              attn_metadata=attn_metadata,
                              spec_metadata=spec_metadata,
                              prefill_graph_prefix=True,
                              **kwargs)
            hidden = self._forward_prefill_tail(pair,
                                                attn_metadata,
                                                position_ids,
                                                compact,
                                                unfinished,
                                                spec_metadata=spec_metadata,
                                                **kwargs)
        else:
            hidden = self.model(input_ids=input_ids,
                                position_ids=position_ids,
                                attn_metadata=attn_metadata,
                                num_unfinished=unfinished,
                                **kwargs)
        # The sampler indexes but discards non-final context rows.
        if unfinished and unfinished == attn_metadata.num_seqs:
            vocab = self.model_config.pretrained_config.vocab_size
            return hidden.new_zeros((unfinished, vocab), dtype=torch.float32)
        if unfinished:
            # Keep the original GEMM shape and request order. The bias-free
            # LM head maps each zero placeholder to zero logits.
            hidden = torch.nn.functional.pad(hidden, (0, 0, unfinished, 0))
        # Compaction already selected the rows that the logits processor needs.
        project_all = compact or return_context_logits
        return self.logits_processor.forward(hidden, self.lm_head,
                                             attn_metadata, project_all)


@register_auto_model("Qwen3ForTextEmbedding")
class Qwen3ForTextEmbedding(DecoderModelForCausalLM[Qwen3Model, Qwen3Config]):
    """Qwen3-Embedding family (0.6B / 4B / 8B).

    The Qwen3 decoder backbone exposed as a sentence-embedding model: `forward`
    returns the L2-normalized last-token hidden state (the sentence embedding)
    instead of vocabulary logits. This matches the model's sentence-transformers
    pipeline (Transformer -> Pooling[last-token] -> Normalize) and SGLang's
    `Pooler(PoolingType.LAST, normalize=True)`.
    """

    def __init__(self, model_config: ModelConfig[Qwen3Config]):
        # lm_head is intentionally not allocated: like Qwen2ForRewardModel we call
        # nn.Module.__init__ directly instead of DecoderModelForCausalLM.__init__,
        # which avoids a vocab x hidden parameter we never use and sidesteps
        # tied-embedding checkpoint handling (0.6B/4B tie word embeddings).
        nn.Module.__init__(self)
        self.model_config = model_config
        self.model = Qwen3Model(model_config)
        # Pipeline-parallel init (DecoderModelForCausalLM.__pp_init__) reads these;
        # we never run them (encode is single-GPU, the embeddings command rejects
        # PP), but define them empty so the class can't trip an AttributeError if a
        # future multi-GPU encode path constructs it.
        self.prologue = []
        self.epilogue = []

    def load_weights(self, weights: dict, **kwargs):
        # Qwen3-Embedding ships a sentence-transformers export of the *bare* Qwen3
        # backbone: checkpoint keys are prefix-less ("layers.N...", "embed_tokens.*",
        # "norm.*") with no "model." prefix and no lm_head. Our backbone is nested
        # under self.model, so prepend "model." to match the module names. Keys that
        # already carry the prefix (a plain Qwen3ForCausalLM checkpoint) are left
        # as-is, and the inherited loader ignores any unmatched (e.g. lm_head) keys.
        weights = {
            (k if k.startswith("model.") else f"model.{k}"): v
            for k, v in weights.items()
        }
        super().load_weights(weights, **kwargs)

    def forward(self,
                attn_metadata: AttentionMetadata,
                input_ids: torch.IntTensor,
                position_ids: Optional[torch.IntTensor] = None,
                inputs_embeds: Optional[torch.FloatTensor] = None,
                **kwargs) -> torch.Tensor:
        assert attn_metadata.seq_lens is not None

        hidden_states = self.model(attn_metadata,
                                   input_ids,
                                   position_ids=position_ids,
                                   inputs_embeds=inputs_embeds)

        # Last-token pooling + L2 normalization (sentence-transformers
        # Pooling[pooling_mode_lasttoken=true] -> Normalize). hidden_states is the
        # packed [total_tokens, hidden] tensor; take each sequence's final token.
        # Normalize in fp32 (matching sentence-transformers / the HF reference)
        # then cast back, so the unit-norm is precise even for bf16/fp16 weights.
        end_indices = torch.cumsum(
            attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
        pooled = hidden_states[end_indices]
        normalized = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
        return normalized.to(pooled.dtype)


@register_auto_model("Qwen3ForTextReranking")
class Qwen3ForTextReranking(DecoderModelForCausalLM[Qwen3Model, Qwen3Config]):
    """Qwen3-Reranker family exposed as a scalar text-reranking model.

    The published checkpoints are causal language models whose relevance
    probability is the two-token softmax over ``yes`` and ``no``. A one-row
    head with ``W_yes - W_no`` produces the equivalent pre-sigmoid logit while
    avoiding a full vocabulary projection during inference.
    """

    # Published checkpoints record these values in 1_LogitScore/config.json.
    _YES_TOKEN_ID = 9693
    _NO_TOKEN_ID = 2152

    def __init__(self, model_config: ModelConfig[Qwen3Config]) -> None:
        nn.Module.__init__(self)
        self.model_config = model_config

        config = model_config.pretrained_config
        self._yes_token_id, self._no_token_id = self._load_score_token_ids(
            config)
        self.model = Qwen3Model(model_config)
        self.score = Linear(config.hidden_size,
                            1,
                            bias=False,
                            dtype=config.torch_dtype)
        self.prologue = []
        self.epilogue = [self.score]

    @classmethod
    def _load_score_token_ids(cls, config: Qwen3Config) -> tuple[int, int]:
        checkpoint_dir = getattr(config, "_name_or_path", None)
        if not checkpoint_dir:
            return cls._YES_TOKEN_ID, cls._NO_TOKEN_ID

        score_config_path = (Path(checkpoint_dir) / "1_LogitScore" /
                             "config.json")
        try:
            with score_config_path.open(encoding="utf-8") as config_file:
                score_config = json.load(config_file)
        except FileNotFoundError:
            return cls._YES_TOKEN_ID, cls._NO_TOKEN_ID
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read Qwen3 reranker score config at "
                             f"{score_config_path}: {error}") from error

        try:
            yes_token_id = score_config["true_token_id"]
            no_token_id = score_config["false_token_id"]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"Qwen3 reranker score config at {score_config_path} must "
                "define true_token_id and false_token_id.") from error

        for field_name, token_id in (("true_token_id", yes_token_id),
                                     ("false_token_id", no_token_id)):
            if (not isinstance(token_id, int) or isinstance(token_id, bool)
                    or token_id < 0):
                raise ValueError(
                    f"{field_name} in {score_config_path} must be a "
                    f"non-negative integer; got {token_id!r}.")

        return yes_token_id, no_token_id

    @staticmethod
    def _derive_score_weight(
            weights: dict,
            tie_word_embeddings: bool,
            yes_token_id: int = _YES_TOKEN_ID,
            no_token_id: int = _NO_TOKEN_ID) -> tuple[str, torch.Tensor]:
        """Build the scalar head from the checkpoint's yes/no token rows."""
        source_names = ["lm_head.weight"]
        if tie_word_embeddings:
            source_names.append("model.embed_tokens.weight")
        for source_name in source_names:
            if source_name in weights:
                source = weights[source_name]
                yes = source[yes_token_id:yes_token_id + 1]
                no = source[no_token_id:no_token_id + 1]
                return source_name, yes - no
        raise ValueError(
            "Qwen3 reranker checkpoint must contain lm_head.weight unless "
            "tie_word_embeddings is enabled and model.embed_tokens.weight "
            "is present.")

    def load_weights(self, weights: dict, **kwargs) -> None:
        source_name, score_weight = self._derive_score_weight(
            weights, self.model_config.pretrained_config.tie_word_embeddings,
            self._yes_token_id, self._no_token_id)
        weights["score.weight"] = score_weight
        # An untied LM head is not otherwise consumed by this model. Releasing
        # it here keeps peak host memory bounded for the 8B checkpoint.
        if (source_name == "lm_head.weight"
                and hasattr(weights, "mark_consumed")):
            weights.mark_consumed("lm_head")
        elif source_name == "lm_head.weight":
            del weights[source_name]
        super().load_weights(weights, **kwargs)

    def forward(self,
                attn_metadata: AttentionMetadata,
                input_ids: torch.IntTensor,
                position_ids: Optional[torch.IntTensor] = None,
                inputs_embeds: Optional[torch.FloatTensor] = None,
                **kwargs) -> torch.Tensor:
        assert attn_metadata.seq_lens is not None

        hidden_states = self.model(attn_metadata,
                                   input_ids,
                                   position_ids=position_ids,
                                   inputs_embeds=inputs_embeds)
        end_indices = torch.cumsum(attn_metadata.seq_lens, dim=0) - 1
        return self.score(hidden_states[end_indices])
