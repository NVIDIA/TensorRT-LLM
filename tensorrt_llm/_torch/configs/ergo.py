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

from typing import Any

from transformers.configuration_utils import PretrainedConfig


class ErgoConfig(PretrainedConfig):
    """Amazon Ergo (`ErgoForCausalLM`, `model_type: ergo`).

    The checkpoint states its attention pattern as `global_attention_every_n_layers` and
    `local_attention_window`. The decoder and KV cache share one window under both field names.
    The global attention interval determines which layers use full attention.
    """

    model_type = "ergo"
    attribute_map = {"local_attention_window": "sliding_window"}
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # Only sliding layers use RoPE. The native config stores their base by layer type.
        rope = getattr(self, "rope_parameters", None)
        sliding = rope.get("sliding_attention") if isinstance(rope, dict) else None
        if isinstance(sliding, dict) and getattr(self, "rope_theta", None) is None:
            self.rope_theta = sliding.get("rope_theta")
        every = getattr(self, "global_attention_every_n_layers", None)
        window = getattr(self, "local_attention_window", None)
        num_layers = getattr(self, "num_hidden_layers", None)
        if every and window and num_layers and getattr(self, "layer_types", None) is None:
            self.layer_types = [
                "full_attention" if (i + 1) % every == 0 else "sliding_attention"
                for i in range(num_layers)
            ]
