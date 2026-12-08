# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: mistral-large-4-nvfp4 / sm_10x / default (skeleton stub; core owns forward).

One ModelCore whose parallel layout comes from the engine's Mapping (sm_103 validated for
4-rank tp4, tep4, dep4, dep4 with enable_lm_head_tp_in_adp=True, and tp4 with MoE TP2 x EP2).
Text only and speculation off.
"""

from __future__ import annotations

from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM


class MistralLarge4DefaultModelingV2(DecoderModel):
    """Unified Mapping-driven core for Mistral-Large-4-1T-A52B-NVFP4 (implemented by core task)."""

    def __init__(self, model_config: ModelConfig):
        raise NotImplementedError(
            "MistralLarge4DefaultModelingV2 is a routing-task stub; full model is implemented in core"
        )


class ModelingV2MistralLarge4Nvfp4Sm10xDefault(
    DecoderModelForCausalLM[MistralLarge4DefaultModelingV2, PretrainedConfig]
):
    """Causal-LM shell for mistral_large_4_nvfp4__sm_10x__default (implemented by core task)."""

    def __init__(self, model_config: ModelConfig):
        raise NotImplementedError(
            "ModelingV2MistralLarge4Nvfp4Sm10xDefault is a routing-task stub; "
            "full model is implemented in core"
        )
