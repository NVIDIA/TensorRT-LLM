# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Create the configured EPLB engine and expose its V1 import paths."""

import os
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Optional

from tensorrt_llm._torch.moe.core.eplb.context import \
    _current_moe_load_balancer as _current_moe_load_balancer
from tensorrt_llm._torch.moe.core.moe_load_balancer import (
    MOE_LOAD_BALANCER_MODES, BaseMoeLoadBalancer, GenerationProgress,
    HostMoeTensorSharer, MoeLayerLoadBalancer, MoeLoadBalancer,
    MoeLoadBalancerIterContext, SingleLayerMoeLoadBalancer,
    _balances_architecture, _tensor_to_weight,
    adaptive_only_moe_model_arch_list, get_moe_load_balancer,
    moe_load_balancer_add_single_layer, moe_load_balancer_mode,
    moe_load_balancer_set_repeated_for_next_layer, moe_model_arch_list,
    per_layer_dynamic_only_moe_model_arch_list)
from tensorrt_llm._torch.utils import EventType
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig

    from .moe_warmup_placement import WarmupPlacementController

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
    "_tensor_to_weight",
    "adaptive_only_moe_model_arch_list",
    "get_moe_load_balancer",
    "maybe_create_moe_load_balancer",
    "moe_load_balancer_add_single_layer",
    "moe_load_balancer_mode",
    "moe_load_balancer_set_repeated_for_next_layer",
    "moe_model_arch_list",
    "per_layer_dynamic_only_moe_model_arch_list",
]


def maybe_create_moe_load_balancer(
    model_config, mapping: Optional[Mapping]
) -> AbstractContextManager[BaseMoeLoadBalancer | None]:
    ep_rank = model_config.mapping.moe_ep_rank
    ep_size = model_config.mapping.moe_ep_size
    model_arch = model_config.pretrained_config.architectures[0]
    using_ep = mapping and mapping.moe_ep_size > 1
    config = model_config.moe_load_balancer
    mode = getattr(config, "mode", "standard")
    in_supported_model_arch = _balances_architecture(model_arch, mode)
    using_smart_router = mapping and mapping.moe_cluster_size > 1
    moe_load_balancer: AbstractContextManager[BaseMoeLoadBalancer
                                              | None] = nullcontext()
    if config is not None and mode in ("per_layer_dynamic", "adaptive"):
        name = "per-layer dynamic" if mode == "per_layer_dynamic" else "adaptive"
        if not in_supported_model_arch:
            raise ValueError(f"{name} EPLB does not support model architecture "
                             f"{model_arch!r}")
        if not using_ep:
            raise ValueError(f"{name} EPLB requires expert "
                             "parallelism (moe_ep_size > 1)")
        if using_smart_router:
            raise ValueError(f"{name} EPLB is incompatible with smart routing "
                             "(moe_cluster_size > 1)")
        if mode == "per_layer_dynamic" and mapping.moe_tp_size != 1:
            # Each EP group plans its helper slots alone, but the combine reduces across MoE TP.
            raise ValueError("per-layer dynamic EPLB requires moe_tp_size 1, "
                             f"got {mapping.moe_tp_size}")
    if getattr(config, "warmup_placement", None) is not None:
        if not in_supported_model_arch:
            raise ValueError(
                f"warmup placement does not support model architecture {model_arch!r}"
            )
        if not using_ep:
            raise ValueError(
                "warmup placement requires expert parallelism (moe_ep_size > 1)"
            )
        if using_smart_router:
            raise ValueError(
                "warmup placement is incompatible with smart routing (moe_cluster_size > 1)"
            )
        if mapping.world_size != ep_size:
            raise ValueError(
                "warmup placement requires pure expert parallelism: "
                f"world size {mapping.world_size} != moe_ep_size {ep_size}")

    if moe_load_balancer_mode(model_config, mapping) is not None:
        config.setup(ep_rank=ep_rank, ep_size=ep_size)
        if mode == "per_layer_dynamic":
            from .per_layer_dynamic_eplb import PerLayerDynamicMoeLoadBalancer

            moe_load_balancer = PerLayerDynamicMoeLoadBalancer(
                ep_rank=ep_rank,
                ep_size=ep_size,
                config=config,
                mapping=mapping,
            )
            logger.info(
                "Created per-layer dynamic MoE LoadBalancer, num_slots=%s, "
                "auxiliary_sms=%s, planner=%s, helper_slot_mode=%s...",
                config.num_slots,
                getattr(config, "auxiliary_sms", 4),
                getattr(config, "planner", "halo_q"),
                getattr(config, "helper_slot_mode", "per_layer_resident"),
            )
        elif mode == "adaptive":
            from tensorrt_llm._utils import normalize_disagg_role

            from .adaptive_eplb import AdaptiveMoeLoadBalancer

            # The role the launcher exports to every rank of the server: a context server is
            # refused, an aggregated one balances only the steps without context tokens.
            role = normalize_disagg_role(os.environ.get("TRTLLM_DISAGG_ROLE"))
            moe_load_balancer = AdaptiveMoeLoadBalancer(ep_rank=ep_rank,
                                                        ep_size=ep_size,
                                                        config=config,
                                                        mapping=mapping,
                                                        server_role=role)
            logger.info("Created adaptive MoE LoadBalancer, num_slots=%s...",
                        config.num_slots)
        elif mode == "standard":
            if config.layer_updates_per_iter > 0:
                # TODO: remove this when supported.
                # cpu_arch = platform.machine().lower()
                # assert cpu_arch == 'aarch64', "online load balancer only support aarch64, e.g. GB200 now, x86 coming soon."
                pass

            warmup_placement = _create_warmup_placement(model_config, ep_rank,
                                                        ep_size)
            moe_load_balancer = MoeLoadBalancer(
                ep_rank=ep_rank,
                ep_size=ep_size,
                layer_updates_per_iter=config.layer_updates_per_iter,
                warmup_placement=warmup_placement)
            logger.info(
                "Created standard MoE LoadBalancer, layer_updates_per_iter=%s, "
                "warmup placement %s...",
                config.layer_updates_per_iter,
                "on" if warmup_placement is not None else "off",
            )
        else:
            raise ValueError(f"Unknown MoE load-balancer mode: {mode!r}")
    return moe_load_balancer


def _create_warmup_placement(
        model_config: "ModelConfig", ep_rank: int,
        ep_size: int) -> Optional["WarmupPlacementController"]:
    """The controller of ``moe_load_balancer.warmup_placement``, or None when unset."""
    settings = getattr(model_config.moe_load_balancer, "warmup_placement", None)
    if settings is None:
        return None
    from .moe_warmup_placement import (OnlineDriftConfig,
                                       WarmupPlacementController,
                                       register_controller)

    # MoE layers past the target's decoder layers are draft (MTP) layers.
    text_config = getattr(model_config.pretrained_config, "text_config", None)
    if text_config is None:
        text_config = model_config.pretrained_config
    num_layers = getattr(text_config, "num_hidden_layers", None)
    drift_config = OnlineDriftConfig(step_ema=settings.step_ema,
                                     drift_alpha=settings.drift_alpha)
    controller = WarmupPlacementController(settings,
                                           ep_rank=ep_rank,
                                           ep_size=ep_size,
                                           num_target_layers=num_layers,
                                           drift_config=drift_config)
    register_controller(controller)
    return controller
