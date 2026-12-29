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


# A workaround until the installed transformers ships an Ergo config.
class ErgoConfig(PretrainedConfig):
    """Amazon Ergo (`ErgoForCausalLM`, `model_type: ergo`).

    The checkpoint states its attention pattern as `global_attention_every_n_layers` and
    `local_attention_window`. The runtime sizes each layer's KV cache from `layer_types` and
    `sliding_window`, so both are derived here: layer `i` attends globally when
    `(i + 1) % global_attention_every_n_layers == 0` and within the window otherwise.
    """

    model_type = "ergo"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        every = getattr(self, "global_attention_every_n_layers", None)
        window = getattr(self, "local_attention_window", None)
        num_layers = getattr(self, "num_hidden_layers", None)
        if every and window and num_layers and not getattr(self, "layer_types", None):
            self.layer_types = [
                "full_attention" if (i + 1) % every == 0 else "sliding_attention"
                for i in range(num_layers)
            ]
        if (
            window
            and getattr(self, "layer_types", None)
            and getattr(self, "sliding_window", None) is None
        ):
            self.sliding_window = window
