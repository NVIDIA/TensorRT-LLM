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
"""Serving extension for MiniMax-M3 checkpoints."""

from typing import Any, Dict

from tensorrt_llm.serve.serving_extensions import ServingExtension, register_serving_extension


@register_serving_extension(model_types=("minimax_m3", "minimax_m3_vl"))
class MiniMaxM3ServingExtension(ServingExtension):
    """Disable MiniMax-M3's adaptive reasoning for direct decision-label reads."""

    def decision_chat_template_kwargs(self) -> Dict[str, Any]:
        """Prefill ``</mm:think>`` so the first generated token is the answer label."""
        return {"thinking_mode": "disabled"}
