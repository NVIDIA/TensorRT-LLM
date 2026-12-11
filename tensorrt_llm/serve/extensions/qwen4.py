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
"""Serving extension for Qwen4 checkpoints rendered by ``Qwen4Tokenizer``."""

from typing import Any, Dict, Optional

from tensorrt_llm.inputs.qwen4_thinking import (
    is_qwen4_tokenizer,
    normalize_qwen4_chat_template_kwargs,
    normalize_qwen4_reasoning_effort,
    resolve_qwen4_thinking_enabled,
)
from tensorrt_llm.serve.extensions.qwen3_8 import apply_qwen38_chat_extensions
from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest
from tensorrt_llm.serve.serving_extensions import ServingExtension, register_serving_extension


def renders_with_qwen4_tokenizer(res: Any, chat_template: Optional[str] = None) -> bool:
    """Return whether ``res`` renders chats with ``Qwen4Tokenizer`` (not a Jinja template)."""
    tokenizer = getattr(res, "tokenizer", None)
    if tokenizer is None or not is_qwen4_tokenizer(tokenizer):
        return False
    from tensorrt_llm.inputs.utils import uses_tokenizer_native_renderer

    inner = getattr(tokenizer, "tokenizer", tokenizer)
    template = chat_template or getattr(res, "default_chat_template", None)
    return uses_tokenizer_native_renderer(inner, getattr(res, "processor", None), template)


def qwen4_chat_template_kwargs(request: ChatCompletionRequest) -> dict[str, Any]:
    """Normalize ``chat_template_kwargs`` and forward an explicit top-level ``reasoning_effort``."""
    normalized = normalize_qwen4_chat_template_kwargs(request.chat_template_kwargs)
    if (
        "reasoning_effort" not in normalized
        and "reasoning_effort" in request.model_fields_set
        and request.reasoning_effort is not None
    ):
        mapped = normalize_qwen4_reasoning_effort(request.reasoning_effort)
        switch = normalized.get("enable_thinking")
        turns_off = mapped == "off"
        if switch is None or turns_off != switch:
            normalized["reasoning_effort"] = mapped
            normalized["enable_thinking"] = not turns_off
    return normalized


@register_serving_extension(
    model_types=("qwen4_exp", "qwen4_moe"),
    reasoning_parsers=("qwen4",),
)
class Qwen4ServingExtension(ServingExtension):
    """Map OpenAI ``reasoning_effort`` and thinking kwargs for ``Qwen4Tokenizer``."""

    omit_chat_eos = True

    def structured_output_format(
        self, content: Dict[str, Any], chat_template_kwargs: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Place structured output after the prefilled ``<think>`` block when thinking is on."""
        if not resolve_qwen4_thinking_enabled(chat_template_kwargs):
            return None
        return {
            "type": "sequence",
            "elements": [
                {
                    "type": "tag",
                    "begin": "",
                    "content": {"type": "any_text"},
                    "end": "</think>",
                },
                content,
            ],
        }

    def apply_chat_extensions_with_resources(
        self, request: ChatCompletionRequest, res: Any
    ) -> None:
        if not renders_with_qwen4_tokenizer(res, request.chat_template):
            tokenizer = getattr(res, "tokenizer", None)
            if tokenizer is not None and not is_qwen4_tokenizer(tokenizer):
                # Jinja-rendered qwen4_exp checkpoints (e.g. Qwen3.8-Flash-Next)
                # share this model_type and use Qwen3.8's effort forwarding.
                apply_qwen38_chat_extensions(request)
            return
        client_keys = {k for k, v in (request.chat_template_kwargs or {}).items() if v is not None}
        kwargs = qwen4_chat_template_kwargs(request)
        added = set(kwargs) - client_keys
        request.chat_template_kwargs = kwargs
        if added or request.injected_chat_template_kwargs:
            injected = sorted(
                ({*(request.injected_chat_template_kwargs or ()), *added}) & set(kwargs)
            )
            request.injected_chat_template_kwargs = injected or None
