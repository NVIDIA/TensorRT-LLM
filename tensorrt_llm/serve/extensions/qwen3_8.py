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
"""Serving extensions for Qwen3.5 VLMs and Qwen3.8 checkpoints."""

from typing import Any, Dict, Optional

from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest
from tensorrt_llm.serve.serving_extensions import ServingExtension, register_serving_extension

# Qwen3.8 chat templates accept only low, medium, and xhigh (default).
# Forced-thinking checkpoints (e.g. Qwen3.8-2.4T-A95B) reject
# enable_thinking=False, so "none" maps to "low"; callers that want thinking
# off on hybrid checkpoints pass chat_template_kwargs={"enable_thinking": false}.
_EFFORT_MAP: dict[str, str] = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "xhigh",
    "xhigh": "xhigh",
    "max": "xhigh",
}


def normalize_qwen38_effort(effort: Any) -> Optional[str]:
    """Map an API effort onto Qwen3.8's ``low``, ``medium``, or ``xhigh``."""
    value = getattr(effort, "value", effort)
    return _EFFORT_MAP.get(value.strip().lower()) if isinstance(value, str) else None


def _apply_effort(kwargs: dict[str, Any], injected: list[str], raw: Any) -> bool:
    mapped = normalize_qwen38_effort(raw)
    if mapped is not None and kwargs.get("enable_thinking") is not False:
        kwargs["reasoning_effort"] = mapped
        injected.append("reasoning_effort")
        return True
    return False


def apply_qwen38_chat_extensions(request: ChatCompletionRequest) -> None:
    """Normalize server-injected efforts and forward explicit top-level ``reasoning_effort``."""
    kwargs = dict(request.chat_template_kwargs or {})
    injected = list(request.injected_chat_template_kwargs or ())
    changed = False

    if "reasoning_effort" in kwargs and "reasoning_effort" in injected:
        _apply_effort(kwargs, injected, kwargs.pop("reasoning_effort"))
        changed = True
    elif (
        "reasoning_effort" not in kwargs
        and "reasoning_effort" in request.model_fields_set
        and request.reasoning_effort is not None
    ):
        changed = _apply_effort(kwargs, injected, request.reasoning_effort)

    if changed:
        request.chat_template_kwargs = kwargs
        request.injected_chat_template_kwargs = sorted(set(injected) & set(kwargs)) or None


@register_serving_extension(model_types=("qwen3_5", "qwen3_5_moe"))
class Qwen35VLServingExtension(ServingExtension):
    """Full-layer prompt handoff for Qwen3.5 vision-language checkpoints."""

    supports_prompt_split = True

    def requires_split_decode_state(self, model_config: Any, token_ids: list[int]) -> bool:
        # Media placeholder IDs can be expanded, but vision delimiters survive expansion.
        return any(
            token_id in token_ids
            for token_id in (model_config.vision_start_token_id, model_config.vision_end_token_id)
        )

    def prefill_backoff(self, model_config: Any, *, mtp_enabled: bool) -> int:
        """Leave one GDN update and enough known tokens for MTP lookahead."""
        # Qwen3Next reuses one MTP layer at every draft step. Older configs
        # can omit the layer count. GDN and MTP both need the same last token.
        text_config = getattr(model_config, "text_config", None) or model_config
        if mtp_enabled and getattr(text_config, "mtp_num_hidden_layers", 1) != 1:
            raise ValueError("Prompt split requires a single shared MTP layer")
        return 1


@register_serving_extension(
    model_types=("qwen3_5_moe_text",),
    reasoning_parsers=("qwen3_5",),
)
class Qwen38ServingExtension(ServingExtension):
    """Reasoning-effort forwarding and structured-output placement for Qwen3.8."""

    def normalize_reasoning_effort(self, effort: str) -> Optional[str]:
        return normalize_qwen38_effort(effort)

    def structured_output_format(
        self, content: Dict[str, Any], chat_template_kwargs: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        if (chat_template_kwargs or {}).get("enable_thinking") is False:
            return None
        return {
            "type": "sequence",
            "elements": [
                {"type": "tag", "begin": "", "content": {"type": "any_text"}, "end": "</think>"},
                content,
            ],
        }

    def apply_chat_extensions(self, request: ChatCompletionRequest) -> None:
        apply_qwen38_chat_extensions(request)
