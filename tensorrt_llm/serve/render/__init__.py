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
"""Prompt preparation: the one implementation behind rendering and execution.

A chat request becomes a prompt here, for every caller: the chat route, the
KV-aware router, ``count_tokens``, the resource governor, Responses, and the
standalone renderer. The package builds without an executor, model weights or a
GPU. See :mod:`.chat` for the pipeline and :mod:`.resources` for loading.
"""

from .api_router import attach_render_routes, mount_render_endpoints, render_endpoints_enabled
from .chat import (
    PreparedChat,
    arender_chat,
    prefer_native_ids_for_chat,
    prepare_chat_request,
    prompt_tokens_excluded_from_usage,
    render_chat,
    render_chat_for_length,
    render_conversation,
    render_conversation_with_media,
    tokenize_rendered,
)
from .fingerprint import (
    compute_fingerprint,
    fingerprint_mismatch,
    fingerprint_summary,
    fingerprints_match,
    worker_resolves_thinking,
)
from .prompt_embeds import resource_continuation, resource_tokenizer, splice_chat_prompt_embeds
from .prompt_types import (
    RENDERED_REQUEST_SCHEMA_VERSION,
    HarmonyConversionError,
    PreparedContext,
    RenderedPrompt,
    RenderedRequest,
    UnrenderableMessagesError,
    UnsupportedRenderError,
)
from .resources import RenderResources, harmony_enabled_for
from .serving import RenderRequestError, ServingRender

__all__ = [
    "RENDERED_REQUEST_SCHEMA_VERSION",
    "RenderedRequest",
    "PreparedChat",
    "PreparedContext",
    "RenderRequestError",
    "RenderResources",
    "RenderedPrompt",
    "ServingRender",
    "HarmonyConversionError",
    "UnrenderableMessagesError",
    "UnsupportedRenderError",
    "arender_chat",
    "attach_render_routes",
    "compute_fingerprint",
    "fingerprint_mismatch",
    "fingerprint_summary",
    "fingerprints_match",
    "harmony_enabled_for",
    "mount_render_endpoints",
    "prefer_native_ids_for_chat",
    "prepare_chat_request",
    "prompt_tokens_excluded_from_usage",
    "render_chat",
    "render_chat_for_length",
    "render_conversation",
    "render_conversation_with_media",
    "render_endpoints_enabled",
    "resource_continuation",
    "resource_tokenizer",
    "splice_chat_prompt_embeds",
    "tokenize_rendered",
    "worker_resolves_thinking",
]
