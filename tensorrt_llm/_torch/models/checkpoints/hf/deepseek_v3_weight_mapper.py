# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import re

from tensorrt_llm._torch.models.checkpoints.checkpoint_catalog import CheckpointCatalog
from tensorrt_llm._torch.models.checkpoints.hf.weight_mapper import HfWeightMapper
from tensorrt_llm._torch.models.checkpoints.weight_load_plan import (
    WeightDemand,
    WeightLoadOrderConfidence,
    WeightLoadPlan,
    WeightLoadPlanCoverage,
)
from tensorrt_llm._torch.models.modeling_utils import register_mapper
from tensorrt_llm.checkpoint_format import CheckpointFormat

_LAYER = re.compile(r"model\.layers\.(\d+)\.")
_ROUTED_EXPERT = re.compile(r"(.+\.mlp\.experts)\.(\d+)\.")


@register_mapper(CheckpointFormat.HF, "DeepseekV3ForCausalLM")
@register_mapper(CheckpointFormat.HF, "DeepseekV32ForCausalLM")
class DeepseekV3HfWeightMapper(HfWeightMapper):
    def build_weight_load_plan(self, catalog: CheckpointCatalog) -> WeightLoadPlan:
        """Build an exact plan of the checkpoint tensors that this rank loads.

        ``DeepseekV3WeightLoader`` reads the tensors of a routed expert only
        through the model's MoE layer of that expert, and only for the
        experts that the layer loads (see :meth:`_loaded_experts`). Its
        quantization methods also read every expert's tensors of at most one
        element, the global scales they reduce over all experts. The plan
        holds those expert tensors and every tensor that is not a routed
        expert's.
        """
        if self._model is None:
            raise ValueError("weight mapper must be initialized before building a load plan")
        loaded_experts = self._loaded_experts()
        source_names = []
        for tensor in catalog.tensors:
            routed = _ROUTED_EXPERT.match(tensor.name)
            if (
                routed is None
                or int(routed.group(2)) in loaded_experts.get(routed.group(1), ())
                or (tensor.shape is not None and math.prod(tensor.shape) <= 1)
            ):
                source_names.append(tensor.name)
        mapping = self._model.model_config.mapping
        plan = WeightLoadPlan(
            catalog_id=catalog.catalog_id,
            rank=mapping.rank,
            world_size=mapping.world_size,
            coverage=WeightLoadPlanCoverage.EXACT,
            ordering=WeightLoadOrderConfidence.OPAQUE,
            demands=(
                WeightDemand(
                    group_id="rank_tensors",
                    source_names=tuple(source_names),
                    destination_ranks=(mapping.rank,),
                ),
            ),
        )
        plan.validate_against(catalog)
        return plan

    def _loaded_experts(self) -> dict[str, set[int]]:
        """Return the experts that each MoE layer loads, by its checkpoint module name.

        A layer loads its initial local experts and, when its load balancer
        keeps host weights, the experts whose host weights this rank shares.
        An MTP layer reads the checkpoint's MTP layers in turn, as
        ``DeepseekV3WeightLoader`` maps them.
        """
        config = self._model.config
        num_hidden_layers = config.num_hidden_layers
        checkpoint_nextn = getattr(config, "_ckpt_num_nextn_predict_layers", None) or getattr(
            config, "num_nextn_predict_layers", 0
        )
        loaded: dict[str, set[int]] = {}
        for name, module in self._model.named_modules():
            expert_ids = getattr(module, "initial_local_expert_ids", None)
            if expert_ids is None or not name.endswith(".mlp.experts"):
                continue
            layer = _LAYER.match(name)
            if layer is not None and checkpoint_nextn and int(layer.group(1)) >= num_hidden_layers:
                checkpoint_layer = (
                    int(layer.group(1)) - num_hidden_layers
                ) % checkpoint_nextn + num_hidden_layers
                name = f"model.layers.{checkpoint_layer}.{name[layer.end() :]}"
            experts = loaded.setdefault(name, set())
            experts.update(expert_ids)
            load_balancer = getattr(module, "layer_load_balancer", None)
            if load_balancer is not None and load_balancer.need_load_shared_weights():
                experts.update(load_balancer.get_load_expert_ids())
        return loaded
