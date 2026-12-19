# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in EKA-1 decoder with BF16 weights on one SM90 GPU."""

from typing import Any

import torch
from torch import nn

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM

from ...._features import (
    ChunkedPrefill,
    DecodeCudaGraph,
    KvCacheBlockReuse,
    OverlapScheduler,
    ReturnRoutedExperts,
    Sleep,
)
from ...._router_index import disable_v2_by_default
from .layers import _RMSNorm, build_layers, eka_config
from .weights import load_eka_weights


class EkaDecoder(DecoderModel):
    """Use the runtime's packed embedding, layer loop and final normalization."""

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        cfg = eka_config(model_config)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16)
        self.layers = build_layers(model_config)
        self.norm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


@disable_v2_by_default
@DecodeCudaGraph.unsupported()
@ChunkedPrefill.unsupported()
@OverlapScheduler.unsupported()
@KvCacheBlockReuse.unsupported()
class ModelingV2Eka1Bf16Sm90Tp1(DecoderModelForCausalLM):
    """Run the EKA-1 base decoder with the engine's untied head and logits processor."""

    opt_in_feature_checks = (ReturnRoutedExperts, Sleep)
    resets_recurrent_state_in_context = True

    def __init__(self, model_config: ModelConfig) -> None:
        cfg = eka_config(model_config)
        super().__init__(
            EkaDecoder(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: Any = None) -> str:
        return "V2"

    @staticmethod
    def requires_kv_cache_manager_v2(pretrained_config: Any = None) -> bool:
        return True

    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        load_eka_weights(self, weights)
