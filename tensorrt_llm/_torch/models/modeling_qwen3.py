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

from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.mapping import Mapping

from ..attention.attention import (maybe_allgather_for_helix_cp,
                                   maybe_slice_for_helix_cp)
from ..attention.backends import AttentionMetadata
from ..attention.backends.fmha.flash_attn4_generation import \
    draft_enabled as fa4_draft_enabled
from ..attention.backends.fmha.registry import (DEFAULT_FMHA_LIBS,
                                                FMHA_LIB_GROUPS, FmhaCls)
from ..attention.backends.interface import PositionalEmbeddingParams, RopeParams
from ..attention.qk_norm_attention import QKNormRoPEAttention
from ..distributed import AllReduceParams
from ..model_config import ModelConfig
from ..modules.decoder_layer import DecoderLayer
from ..modules.embedding import Embedding
from ..modules.gated_mlp import GatedMLP
from ..modules.linear import Linear, TensorParallelMode
from ..modules.rms_norm import RMSNorm
from ..speculative import SpecMetadata
from .modeling_speculative import SpecDecOneEngineForCausalLM
from .modeling_utils import (DecoderModel, DecoderModelForCausalLM,
                             register_auto_model)


def qwen_fmha_libs(
    model_config: ModelConfig,
    base: list[str | FmhaCls] | None = None,
) -> list[str | FmhaCls] | None:
    """Enable optional dense Qwen decode libraries at their model priorities."""
    before_gqa = []
    if os.environ.get("TLLM_QWEN_ENABLE_SAMPLING_SHARED_PREFIX") == "1":
        before_gqa.append("sampling_shared_prefix")
    if os.environ.get("TLLM_QWEN_ENABLE_FLASH_ATTN4_GENERATION") == "1":
        before_gqa.append("flash_attn4_generation")
    beam = (os.environ.get("TLLM_QWEN_ENABLE_BEAM_SHARED_PREFIX") == "1" and
            not (model_config.spec_config and
                 model_config.spec_config.spec_dec_mode.is_eagle3_one_model()))
    return _dense_qwen_fmha_libs(model_config, base, before_gqa, beam)


def qwen_eagle3_draft_fmha_libs(
    target_config: ModelConfig,
    draft_config: ModelConfig,
) -> list[str | FmhaCls] | None:
    """Select FA4 for a dense EAGLE-3 draft with its own KV-cache manager."""
    if os.environ.get("TLLM_QWEN_ENABLE_FLASH_ATTN4_GENERATION") != "1":
        return None
    if (not fa4_draft_enabled() or draft_config.attn_backend.upper() != "TRTLLM"
            or draft_config.sparse_attention_config is not None
            or getattr(draft_config.pretrained_config, "kv_lora_rank", None)):
        return None
    return _dense_qwen_fmha_libs(target_config, None,
                                 ["flash_attn4_generation"], False)


def _dense_qwen_fmha_libs(
    model_config: ModelConfig,
    base: list[str | FmhaCls] | None,
    before_gqa: list[str],
    beam: bool,
) -> list[str | FmhaCls] | None:
    if not before_gqa and not beam:
        return base

    config = model_config.pretrained_config
    # The normalized dense Qwen3.5 text tower can also carry a Qwen3Next config.
    architectures = getattr(config, "architectures", None) or ()
    if (getattr(config, "model_type",
                None) not in ("qwen2", "qwen3", "qwen3_5", "qwen3_5_text")
            and "Qwen3_5ForCausalLM" not in architectures):
        return base
    if (model_config.attn_backend.upper() != "TRTLLM"
            or model_config.sparse_attention_config is not None
            or (getattr(config, "num_experts", 0) or 0) > 0):
        return base
    candidates = list(DEFAULT_FMHA_LIBS if base is None else base)
    native = ("fallback", *FMHA_LIB_GROUPS["fallback"])
    native_start = next((i
                         for i, lib in enumerate(candidates) if lib in native),
                        len(candidates))
    if beam:
        candidates.insert(native_start, "beam_shared_prefix")
    if before_gqa:
        decode_start = next(
            (i for i, lib in enumerate(candidates[:native_start])
             if isinstance(lib, str) and (
                 lib.startswith("gqa_") or lib == "flashinfer_trtllm_gen")),
            native_start)
        candidates[decode_start:decode_start] = before_gqa
    return candidates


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
        fmha_libs: list[str | FmhaCls] | None = None,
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
            fmha_libs=fmha_libs,
        )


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
            fmha_libs=qwen_fmha_libs(model_config),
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
        **kwargs,
    ) -> torch.Tensor:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)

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

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual)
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

    get_eagle3_draft_fmha_libs = staticmethod(qwen_eagle3_draft_fmha_libs)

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
                spec_metadata=spec_metadata,
                mrope_config=mrope_config,
                deepstack_embeds=deepstack_embeds,
                **kwargs,
            )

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
