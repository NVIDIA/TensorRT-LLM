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

import torch

from tensorrt_llm._torch.models.checkpoints.hf.qwen3_5_weight_mapper import Qwen3_5MoeHfWeightMapper
from tensorrt_llm._torch.models.modeling_utils import register_mapper
from tensorrt_llm.checkpoint_format import CheckpointFormat

_IN_PROJ_SUFFIX = ".linear_attn.in_proj.weight"


@register_mapper(CheckpointFormat.HF, "LaraMiniForCausalLM")
class LaraMiniHfWeightMapper(Qwen3_5MoeHfWeightMapper):
    """Weight mapper for Lara Mini checkpoints.

    Lara Mini's Gated DeltaNet layers are Qwen3.5's, stored differently: the input
    projections fused into one ``linear_attn.in_proj`` with rows
    ``[query | key | value | z | b | a]``, and the gated norm named ``out_norm``. This
    mapper restores the Qwen3.5 names, so the Qwen3.5 mapper packs the projections and
    unfuses the stacked experts.
    """

    def _normalize_weight_names(self, weights: dict) -> dict:
        config = self.config.pretrained_config
        key_dim = config.linear_key_head_dim * config.linear_num_key_heads
        value_dim = config.linear_value_head_dim * config.linear_num_value_heads
        num_v_heads = config.linear_num_value_heads
        normalized_weights = {}
        for key, tensor in weights.items():
            if key.endswith(_IN_PROJ_SUFFIX):
                prefix = key.removesuffix(".in_proj.weight")
                if not isinstance(tensor, torch.Tensor):
                    tensor = tensor[...]
                qkv, z, b, a = tensor.split(
                    [2 * key_dim + value_dim, value_dim, num_v_heads, num_v_heads]
                )
                normalized_weights[f"{prefix}.in_proj_qkv.weight"] = qkv
                normalized_weights[f"{prefix}.in_proj_z.weight"] = z
                normalized_weights[f"{prefix}.in_proj_b.weight"] = b
                normalized_weights[f"{prefix}.in_proj_a.weight"] = a
                continue
            normalized_weights[key.replace(".linear_attn.out_norm.", ".linear_attn.norm.")] = tensor
        return super()._normalize_weight_names(normalized_weights)
