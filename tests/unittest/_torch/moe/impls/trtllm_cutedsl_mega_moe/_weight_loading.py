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

"""Shared MegaMoE CuTe DSL weight loading module for CPU and single-GPU tests."""

from __future__ import annotations

import torch
from torch import nn

from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

NUM_EXPERTS = 4
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 64


class _StreamingMoEModule(nn.Module):
    """Minimal single-rank module for the quant-method load path."""

    def __init__(self, weight_loading_mode: MoEWeightLoadingMode, helper_slots: int = 0) -> None:
        super().__init__()
        self.quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
        self.num_experts = NUM_EXPERTS
        self.layer_idx = 0
        self.hidden_size = HIDDEN_SIZE
        self.intermediate_size = INTERMEDIATE_SIZE
        self.is_gated_activation = True
        self.intermediate_size_per_partition = INTERMEDIATE_SIZE
        self.expand_intermediate_size_per_partition = 2 * INTERMEDIATE_SIZE
        self.expert_size_per_partition = NUM_EXPERTS
        self.helper_slots = int(helper_slots)
        self.initial_local_expert_ids = list(range(NUM_EXPERTS))
        self.tp_size = 1
        self.tp_rank = 0
        self.ep_size = 1
        self.ep_rank = 0
        self.dtype = torch.bfloat16
        self.bias = False
        self.weight_loading_mode = weight_loading_mode
        # No EPLB in this test: need_load_shared_weights() must be False.
        self.layer_load_balancer = None

    @property
    def compute_slot_count(self) -> int:
        return int(self.expert_size_per_partition) + self.helper_slots

    def _add_raw_shared_weights_for_unmap(self, weight_tensors: list[torch.Tensor]) -> None:
        # Only forwards to the dynamic load balancer in production; no-op here.
        del weight_tensors
