# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: Qwen3.5/3.6-27B-FP8 / sm_120 / tp4 (engine-facing shell).

The shell declares what the engine needs of a target: the V2 hybrid KV cache manager
(`cache_manager.py`, bf16 paged KV and fp32 recurrent state, no in-forward snapshots), the
text-only admission check, and the post-load construction of the opt-in option objects
(`runtime_options.py`). The decoder core (`Qwen3527BTp4ModelingV2`) holds the layers; its
weights loader and Gated-DeltaNet / attention ops are not written yet, so the core's forward
raises `NotImplementedError` and no request can be served by this target until they land.

Options reach the target through `model_kwargs={"sm120_tp4_options": {...}}`
(`options.py`); all are off by default.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import disable_v2_by_default
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.pyexecutor.config_utils import SSMStatePoolGeometry
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

from .cache_manager import Qwen3527BSm120Tp4CacheManager
from .options import Sm120Tp4Options, options_of
from .runtime_options import Sm120Tp4Runtime, build_runtime

_TEXT_ONLY = (
    "the qwen3_5 modeling_v2 target serves text only; image and video requests need "
    "modeling_v2='off'"
)

_RUNTIME_HOOKS = RuntimeHooks(kv_cache_manager_cls=Qwen3527BSm120Tp4CacheManager)


def _carries_media(data) -> bool:
    """A request's multimodal data holds pixels or encoder embeddings, not only the mRoPE
    bookkeeping a text request of a vision-language checkpoint can carry."""
    data = data or {}
    return (
        data.get("image", {}).get("pixel_values") is not None
        or data.get("video", {}).get("pixel_values_videos") is not None
        or data.get("multimodal_embedding") is not None
    )


class Qwen3527BTp4ModelingV2(DecoderModel):
    """The decoder core. M1 work: weights loader, FP8 projections, GDN and attention ops."""

    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        self.hidden = cfg.hidden_size
        self.vocab = cfg.vocab_size
        self.mapping = model_config.mapping
        self.options: Sm120Tp4Options = (
            options_of(getattr(model_config, "composite_config", None) or cfg) or Sm120Tp4Options()
        )
        self.spec_config = getattr(model_config, "spec_config", None)
        self.runtime: Sm120Tp4Runtime | None = None
        # TODO(M1): layers, weights, FP8 projections, GDN prefill/decode, attention.

    def post_load_weights(self, *, lm_head_weight, broadcast, barrier, all_gather) -> None:
        """Collective, once, after the weights are loaded and before CUDA-graph capture."""
        self.runtime = build_runtime(
            self.options,
            mapping=self.mapping,
            hidden_size=self.hidden,
            vocab_size=self.vocab,
            device=torch.device("cuda", torch.cuda.current_device()),
            lm_head_weight=lm_head_weight,
            speculative=self.spec_config is not None,
            broadcast=broadcast,
            barrier=barrier,
            all_gather=all_gather,
            enable_attention_dp=bool(getattr(self.model_config, "enable_attention_dp", False)),
        )

    def forward(self, attn_metadata, input_ids=None, position_ids=None, inputs_embeds=None):
        raise NotImplementedError(
            "qwen3_5_27b_fp8__sm_120__tp4: the decoder core's weights loader and "
            "Gated-DeltaNet / attention ops are not implemented yet (milestone M1)"
        )


@disable_v2_by_default
class ModelingV2Qwen3527BFp8Sm120Tp4(DecoderModelForCausalLM[Qwen3527BTp4ModelingV2, PretrainedConfig]):
    """Built only when `modeling_v2` is set explicitly."""

    @classmethod
    def get_ssm_state_pool_geometry(
        cls, pretrained_config: PretrainedConfig, dtype: torch.dtype
    ) -> SSMStatePoolGeometry | None:
        """The pool is the plain fp32 state: no special physical encoding to declare."""
        return None

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config=None) -> str:
        return "V2"

    @property
    def runtime_hooks(self) -> RuntimeHooks:
        return _RUNTIME_HOOKS

    def __init__(self, model_config: ModelConfig):
        cfg = model_config.pretrained_config
        text = getattr(cfg, "text_config", None)
        assert text is not None, (
            "this target is the text tower of the composite Qwen3.5 checkpoint; "
            "pretrained_config carries no text_config"
        )
        # Options set by `model_kwargs` live on the composite config; keep them reachable
        # once the engine's pretrained_config is swapped for the text tower.
        raw = getattr(cfg, "sm120_tp4_options", None)
        model_config.pretrained_config = text
        if raw is not None:
            text.sm120_tp4_options = raw
        super().__init__(
            Qwen3527BTp4ModelingV2(model_config),
            config=model_config,
            hidden_size=text.hidden_size,
            vocab_size=text.vocab_size,
        )
        self.logits_processor = LogitsProcessor()

    def validate_request(self, request) -> None:
        if _carries_media(getattr(request, "py_multimodal_data", None)):
            raise ValueError(_TEXT_ONLY)

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_context_logits: bool = False,
        spec_metadata=None,
        lora_params: dict | None = None,
        **kwargs,
    ):
        if any(
            _carries_media(getattr(p, "multimodal_data", None))
            for p in kwargs.get("multimodal_params") or ()
        ):
            raise ValueError(_TEXT_ONLY)
        hidden = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        return self.logits_processor.forward(
            hidden, self.lm_head, attn_metadata, return_context_logits
        )

    def load_weights(self, weights, *args, **kwargs):
        raise NotImplementedError("weights loader not implemented yet (milestone M1)")
