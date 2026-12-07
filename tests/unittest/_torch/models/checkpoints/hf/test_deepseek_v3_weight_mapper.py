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

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from torch import nn

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.auto_mapper import AutoCheckpointMapper
from tensorrt_llm._torch.models.checkpoints.checkpoint_catalog import (
    CheckpointCatalog,
    CheckpointTensor,
)
from tensorrt_llm._torch.models.checkpoints.hf.deepseek_v3_weight_mapper import (
    DeepseekV3HfWeightMapper,
)
from tensorrt_llm._torch.models.checkpoints.weight_load_plan import (
    WeightLoadOrderConfidence,
    WeightLoadPlanCoverage,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

NUM_EXPERTS = 4


@pytest.mark.parametrize("architecture", ["DeepseekV3ForCausalLM", "DeepseekV32ForCausalLM"])
def test_mapper_registration_and_mx_fallback(architecture: str) -> None:
    assert isinstance(AutoCheckpointMapper.get("HF", architecture), DeepseekV3HfWeightMapper)
    assert isinstance(AutoCheckpointMapper.get("MX", architecture), DeepseekV3HfWeightMapper)


def _layer(expert_ids=None, load_balancer=None) -> nn.Module:
    layer = nn.Module()
    layer.mlp = nn.Module()
    if expert_ids is not None:
        layer.mlp.experts = nn.Module()
        layer.mlp.experts.initial_local_expert_ids = expert_ids
        layer.mlp.experts.layer_load_balancer = load_balancer
    return layer


def _expert_tensors(layer: int, expert: int) -> list[CheckpointTensor]:
    prefix = f"model.layers.{layer}.mlp.experts.{expert}"
    return [
        CheckpointTensor(f"{prefix}.gate_proj.weight", shape=(4, 4)),
        CheckpointTensor(f"{prefix}.gate_proj.weight_scale_2", shape=(1,)),
        CheckpointTensor(f"{prefix}.gate_proj.input_scale", shape=()),
    ]


def test_plan_selects_the_experts_that_this_rank_loads() -> None:
    """Check the plan of a model with two hidden layers and two MTP layers.

    The checkpoint has one MTP layer, which both MTP layers of the model load.
    """
    shared_weights = Mock()
    shared_weights.need_load_shared_weights.return_value = True
    shared_weights.get_load_expert_ids.return_value = [3]
    config = SimpleNamespace(
        num_hidden_layers=2, num_nextn_predict_layers=2, _ckpt_num_nextn_predict_layers=1
    )
    model_config = ModelConfig(mapping=Mapping(world_size=4, rank=1, tp_size=4))
    model = nn.Module()
    model.model_config = model_config
    model.config = config
    model.model = nn.Module()
    model.model.layers = nn.ModuleList(
        [_layer(), _layer([0, 1], shared_weights), _layer([2]), _layer([1])]
    )
    mapper = DeepseekV3HfWeightMapper()
    mapper.init_model_and_config(model, model_config)

    dense = [
        CheckpointTensor("model.embed_tokens.weight", shape=(8, 4)),
        CheckpointTensor("model.layers.0.mlp.gate_proj.weight", shape=(4, 4)),
        CheckpointTensor("model.layers.1.mlp.gate.weight", shape=(NUM_EXPERTS, 4)),
        CheckpointTensor("model.layers.1.mlp.shared_experts.gate_proj.weight", shape=(4, 4)),
        CheckpointTensor("model.layers.2.eh_proj.weight", shape=(4, 8)),
    ]
    experts = [
        tensor
        for layer in (1, 2)
        for expert in range(NUM_EXPERTS)
        for tensor in _expert_tensors(layer, expert)
    ]
    catalog = CheckpointCatalog(objects=(), tensors=tuple(dense + experts))

    plan = mapper.build_weight_load_plan(catalog)

    assert plan.coverage is WeightLoadPlanCoverage.EXACT
    assert plan.ordering is WeightLoadOrderConfidence.OPAQUE
    assert (plan.rank, plan.world_size) == (1, 4)
    assert plan.demands[0].destination_ranks == (1,)
    loaded = {(1, 0), (1, 1), (1, 3), (2, 1), (2, 2)}
    scalar_scales = {tensor.name for tensor in experts if tensor.shape != (4, 4)}
    assert plan.selected_tensor_names == {tensor.name for tensor in dense} | scalar_scales | {
        tensor.name for layer, expert in loaded for tensor in _expert_tensors(layer, expert)
    }
