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

"""Resolve the deployment's EPLB mode and preserve the shared engine's original imports."""

from typing import Optional

from tensorrt_llm._torch.utils import EventType
from tensorrt_llm.mapping import Mapping

from .eplb import (
    BaseMoeLoadBalancer,
    GenerationProgress,
    MoeLayerLoadBalancer,
    MoeLoadBalancerIterContext,
    get_moe_load_balancer,
    moe_load_balancer_add_single_layer,
    moe_load_balancer_set_repeated_for_next_layer,
)
from .eplb.context import _current_moe_load_balancer
from .eplb.standard import HostMoeTensorSharer, MoeLoadBalancer, SingleLayerMoeLoadBalancer
from .eplb.standard.layer import _tensor_to_weight

__all__ = [
    "MOE_LOAD_BALANCER_MODES",
    "BaseMoeLoadBalancer",
    "EventType",
    "GenerationProgress",
    "HostMoeTensorSharer",
    "MoeLayerLoadBalancer",
    "MoeLoadBalancer",
    "MoeLoadBalancerIterContext",
    "SingleLayerMoeLoadBalancer",
    "_current_moe_load_balancer",
    "_tensor_to_weight",
    "adaptive_only_moe_model_arch_list",
    "get_moe_load_balancer",
    "moe_load_balancer_add_single_layer",
    "moe_load_balancer_mode",
    "moe_load_balancer_set_repeated_for_next_layer",
    "moe_model_arch_list",
    "per_layer_dynamic_only_moe_model_arch_list",
]

moe_model_arch_list = [
    "DeepseekV3ForCausalLM",
    "DeepseekV32ForCausalLM",
    "DeepseekV4ForCausalLM",
    "DeepseekV41ForCausalLM",
    "DeepseekV41ForConditionalGeneration",
    "GlmMoeDsaForCausalLM",
    "GptOssForCausalLM",
    "KimiK25ForConditionalGeneration",
    "KimiK3ForConditionalGeneration",
    "KimiLinearForCausalLM",
    "MixtralForCausalLM",
    "Llama4ForConditionalGeneration",
    "NemotronHForCausalLM",
    "NemotronH_Omni_Reasoning_V3",
    "NemotronShortcutForCausalLM",
    "Qwen2MoeForCausalLM",
    "Qwen3MoeForCausalLM",
    "Qwen3_5MoeForCausalLM",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    # Composite MoE VLMs are routed through their top-level
    # ConditionalGeneration arch, so EPLB setup must recognize those here (the
    # text-only arches above never match for the VLM wrapper). The inner MoE LM
    # (Qwen3MoeForCausalLM / Qwen3_5MoeForCausalLM) inherits the setup() state
    # via the wrapper's deepcopy of model_config. Same pattern as
    # Llama4ForConditionalGeneration.
    "Qwen3VLMoeForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
]

# Architectures the engine balances under adaptive EPLB only. Under the other
# modes it creates no balancer for them, as for an architecture outside
# moe_model_arch_list: the Kimi K3.1 targets read a static expert placement from
# moe_config.load_balancer themselves (sm_107 dep16, sm_103 DEP16).
adaptive_only_moe_model_arch_list = [
    "KimiK31ForConditionalGeneration",
]

# Architectures the engine balances under per-layer dynamic EPLB only: their MoE
# layers bind their own weights to its arena (per_layer_dynamic_eplb/live_planes.py).
per_layer_dynamic_only_moe_model_arch_list = [
    "KimiK31ForConditionalGeneration",
]


def _balances_architecture(architecture: Optional[str], mode: str) -> bool:
    """Whether the engine balances ``architecture`` under the EPLB config's
    ``mode``: an architecture of ``moe_model_arch_list`` under any mode, one of
    ``adaptive_only_moe_model_arch_list`` under ``adaptive`` only, and one of
    ``per_layer_dynamic_only_moe_model_arch_list`` under ``per_layer_dynamic``
    only."""
    return (
        architecture in moe_model_arch_list
        or (mode == "adaptive" and architecture in adaptive_only_moe_model_arch_list)
        or (
            mode == "per_layer_dynamic"
            and architecture in per_layer_dynamic_only_moe_model_arch_list
        )
    )


#: The EPLB modes ``moe_load_balancer_mode`` reports.
MOE_LOAD_BALANCER_MODES = frozenset({"static", "online", "per_layer_dynamic", "adaptive"})


def moe_load_balancer_mode(model_config, mapping: Optional[Mapping]) -> Optional[str]:
    """Return the EPLB mode the engine runs this model with, or None.

    ``maybe_create_moe_load_balancer`` creates a balancer exactly when this
    returns a mode, so code that decides before the model is built, such as
    the modeling_v2 resolver, agrees with the loader on whether EPLB runs.

    Args:
        model_config: The model's ``ModelConfig``. Its ``moe_load_balancer``
            and the first of ``pretrained_config.architectures`` are read.
        mapping: The mapping the model is built with.

    Returns:
        ``"static"`` for standard EPLB that keeps its initial placement
        (``layer_updates_per_iter == 0``), ``"online"`` for standard EPLB
        that updates layers, ``"per_layer_dynamic"`` for per-layer dynamic
        EPLB, ``"adaptive"`` for adaptive EPLB, and None when no balancer is
        created: no ``moe_load_balancer`` config, an architecture the mode
        does not balance (outside ``moe_model_arch_list``, or of
        ``adaptive_only_moe_model_arch_list`` or
        ``per_layer_dynamic_only_moe_model_arch_list`` under another mode
        than its own), a single EP rank, smart routing
        (``moe_cluster_size > 1``), or per-layer dynamic EPLB with MoE TP
        (``moe_tp_size != 1``).
    """
    config = model_config.moe_load_balancer
    if config is None or mapping is None:
        return None
    mode = getattr(config, "mode", "standard")
    architectures = getattr(model_config.pretrained_config, "architectures", None) or [None]
    if not _balances_architecture(architectures[0], mode):
        return None
    if mapping.moe_ep_size <= 1 or mapping.moe_cluster_size > 1:
        return None
    if mode == "per_layer_dynamic" and mapping.moe_tp_size != 1:
        return None
    if mode == "standard":
        if config.layer_updates_per_iter < 0:
            raise ValueError("layer_updates_per_iter must be non-negative")
        return "online" if config.layer_updates_per_iter > 0 else "static"
    return mode
