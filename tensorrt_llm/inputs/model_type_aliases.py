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
"""Model types and architectures published under another name.

A checkpoint whose ``config.json`` uses an alias is read as the canonical name, so
everything registered for that name (config class, model, weight mapper,
modeling_v2 routing, multimodal placeholders, serving extension) applies. The
Qwen4 release checkpoints (Qwen4-35B-A3B) name the qwen4_exp architecture
``qwen4_moe`` / ``Qwen4MoeForConditionalGeneration``, a model type transformers
does not register.

This module has no dependencies, so the config loader, the input registry and
the serving layer can all import it.
"""

from typing import Optional

MODEL_TYPE_ALIASES = {
    "qwen4_moe": "qwen4_exp",
    "qwen4_moe_text": "qwen4_exp_text",
    "qwen4_moe_vision": "qwen4_exp_vision",
}
ARCHITECTURE_ALIASES = {
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForCausalLM": "Qwen4ExpForCausalLM",
}


def canonical_model_type(model_type: Optional[str]) -> Optional[str]:
    """The model type `model_type` is read as (see `MODEL_TYPE_ALIASES`)."""
    return MODEL_TYPE_ALIASES.get(model_type, model_type)
