# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Resource governor for non-inference runtime operations.

Handles runtime cache-management operations such as KV cache truncation,
separated from the OpenAI-compatible inference server. Communicates with
PyExecutor via a dedicated resource governor queue, bypassing the
LLM/Proxy/Worker chain.
"""

import traceback
from http import HTTPStatus
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI
from starlette.responses import JSONResponse, Response

from tensorrt_llm.executor.request import TruncateKVCacheRequest
from tensorrt_llm.inputs.media_budget import _MediaPolicy
from tensorrt_llm.inputs.multimodal import MultimodalServerConfig
from tensorrt_llm.inputs.utils import ConversationMessage
from tensorrt_llm.logger import logger
from tensorrt_llm.serve.chat_utils import (
    parse_chat_messages_coroutines,
    resolve_top_level_model_type,
)
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    KVCacheTruncateRequest,
    KVCacheTruncateTokensRequest,
    ensure_request_chat_template_allowed,
)
from tensorrt_llm.serve.render import RenderResources, render_conversation_with_media


def _chat_route_request(
    request: KVCacheTruncateRequest, extension: Any, res: Any = None
) -> ChatCompletionRequest:
    """The chat request the chat route renders ``request``'s messages from.

    The model's serving extension derives chat-template kwargs from request-level fields (a
    Mistral-native checkpoint's reasoning effort, for one) and lists them in
    ``injected_chat_template_kwargs``, so a template that does not read one drops it instead
    of rejecting the request. The cache to truncate holds the prompt rendered with both.
    """
    fields: Dict[str, Any] = {
        "model": request.model,
        "messages": request.messages or request.messages_to_retain,
        "chat_template": request.chat_template,
        "chat_template_kwargs": request.chat_template_kwargs,
    }
    if request.reasoning_effort is not None:
        fields["reasoning_effort"] = request.reasoning_effort
    chat_request = ChatCompletionRequest(**fields)
    extension.apply_chat_extensions_with_resources(chat_request, res)
    return chat_request


class ResourceGovernor:
    """Resource governor for runtime cache management operations.

    Owns a direct channel to the PyExecutor's resource governor queue,
    allowing cache-management requests such as KV cache truncation to reach the
    executor without passing through the LLM API, Proxy, or Worker dispatch
    chain.
    """

    def __init__(
        self,
        resource_governor_queue,
        tokenizer,
        model_config,
        processor=None,
        allow_request_chat_template: bool = False,
        harmony_adapter_factory: Optional[Callable] = None,
        chat_template: Optional[str] = None,
        input_processor=None,
        multimodal_server_config: Optional[MultimodalServerConfig] = None,
        _media_policy: _MediaPolicy = _MediaPolicy(),
    ):
        self.resource_governor_queue = resource_governor_queue
        self._media_policy = _media_policy
        # Carries the server's embeddings limit for the truncate routes.
        self.multimodal_server_config = multimodal_server_config
        self.tokenizer = tokenizer
        self.model_config = model_config
        self.processor = processor
        self.input_processor = input_processor
        # Server-side ``--chat_template``: the truncation must tokenize the
        # prompt the chat route executes, so it renders with the same template.
        self.chat_template = chat_template
        self.allow_request_chat_template = allow_request_chat_template
        self._harmony_adapter_factory = harmony_adapter_factory
        self._harmony_adapter = None

    def close(self):
        """Detach the resource governor queue so subsequent requests get 503."""
        self.resource_governor_queue = None

    def register_routes(self, app: FastAPI):
        if self._harmony_adapter_factory is not None:
            handler = self._truncate_kv_cache_harmony
        else:
            handler = self._truncate_kv_cache
        app.add_api_route("/_resource_governor/truncate", handler, methods=["POST"])
        # Alias under the new ``/_control/kv_cache/*`` namespace; kept
        # alongside the legacy ``/_resource_governor/*`` route until all
        # external callers are migrated.
        app.add_api_route("/_control/kv_cache/truncate", handler, methods=["POST"])
        # Token-level variant for callers that already have raw token ids
        # (trace replay, synthetic-prompt benchmarks).  Skips the chat
        # template path so the radix-tree walk targets the exact byte
        # sequence the caller previously sent on a generation request.
        app.add_api_route(
            "/_control/kv_cache/truncate_tokens",
            self._truncate_kv_cache_tokens,
            methods=["POST"],
        )

    def _create_error_response(self, message: str, status_code: int) -> JSONResponse:
        return JSONResponse(content={"error": message}, status_code=status_code)

    def _put_or_unavailable(self, request: TruncateKVCacheRequest) -> Optional[Response]:
        """Put a request on the resource governor queue.

        Returns ``None`` on success, or a 503 response if the resource
        governor has been closed (e.g. during executor shutdown).
        """
        queue = self.resource_governor_queue
        if queue is None:
            return self._create_error_response(
                "Resource governor is shutting down",
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        queue.put(request)
        return None

    def _render_resources(self) -> RenderResources:
        """Resources for the shared prompt-preparation core."""
        model_type = (
            resolve_top_level_model_type(self.model_config)
            if self.model_config is not None
            else None
        )
        resources = RenderResources.from_parts(
            tokenizer=self.tokenizer,
            model_type=model_type,
            hf_config=self.model_config,
            processor=self.processor,
            default_chat_template=getattr(self, "chat_template", None),
        )
        return resources

    async def _convert_messages(
        self,
        messages,
        tool_dicts,
        add_generation_prompt,
        documents,
        chat_template,
        chat_template_kwargs,
        injected_chat_template_kwargs=None,
    ) -> List[int]:
        """Convert chat messages to token IDs via chat template + tokenization."""
        conversation: List[ConversationMessage] = []
        conversation, mm_coroutines, mm_placeholder_counts, _ = parse_chat_messages_coroutines(
            messages,
            self.model_config,
            self.multimodal_server_config,
            processor=self.input_processor,
            _media_policy=self._media_policy,
        )
        rendered, _ = await render_conversation_with_media(
            self._render_resources(),
            mm_coroutines,
            conversation=conversation,
            mm_placeholder_counts=mm_placeholder_counts,
            add_generation_prompt=add_generation_prompt,
            tools=tool_dicts,
            documents=documents,
            chat_template=chat_template,
            chat_template_kwargs=chat_template_kwargs,
            injected_chat_template_kwargs=injected_chat_template_kwargs,
            tokenize=True,
        )
        return rendered.token_ids

    async def _truncate_kv_cache(self, request: KVCacheTruncateRequest) -> Response:
        try:
            ensure_request_chat_template_allowed(request, self.allow_request_chat_template)
            res = self._render_resources()
            extension = res.extension
            tool_dicts = (
                None
                if request.tools is None
                else [extension.serialize_tool(tool) for tool in request.tools]
            )
            chat_request = _chat_route_request(request, extension, res)

            messages_to_retain = (
                await self._convert_messages(
                    request.messages_to_retain,
                    tool_dicts,
                    request.add_generation_prompt,
                    request.documents,
                    request.chat_template,
                    chat_request.chat_template_kwargs or {},
                    chat_request.injected_chat_template_kwargs,
                )
                if request.messages_to_retain
                else []
            )

            messages = (
                await self._convert_messages(
                    request.messages,
                    tool_dicts,
                    request.add_generation_prompt,
                    request.documents,
                    request.chat_template,
                    chat_request.chat_template_kwargs or {},
                    chat_request.injected_chat_template_kwargs,
                )
                if request.messages
                else []
            )

            err = self._put_or_unavailable(
                TruncateKVCacheRequest(
                    messages_to_retain=messages_to_retain,
                    messages=messages,
                )
            )
            return err or Response(status_code=200)
        except ValueError as e:
            return self._create_error_response(str(e), HTTPStatus.BAD_REQUEST)
        except Exception as e:
            logger.error(traceback.format_exc())
            return self._create_error_response(str(e), HTTPStatus.INTERNAL_SERVER_ERROR)

    async def _truncate_kv_cache_harmony(self, request: KVCacheTruncateRequest) -> Response:
        try:
            ensure_request_chat_template_allowed(request, self.allow_request_chat_template)
            if self._harmony_adapter is None:
                self._harmony_adapter = self._harmony_adapter_factory()

            tools_dict = None
            if request.tools:
                tools_dict = [tool.model_dump() for tool in request.tools]

            from tensorrt_llm.serve.harmony_adapter import maybe_transform_reasoning_effort

            reasoning_effort = maybe_transform_reasoning_effort(request.reasoning_effort)

            messages_to_retain = self._harmony_adapter.openai_to_harmony_tokens(
                request.messages_to_retain,
                tools_dict,
                reasoning_effort=reasoning_effort,
                tool_choice=request.tool_choice,
            )
            messages = self._harmony_adapter.openai_to_harmony_tokens(
                request.messages,
                tools_dict,
                reasoning_effort=reasoning_effort,
                tool_choice=request.tool_choice,
            )

            err = self._put_or_unavailable(
                TruncateKVCacheRequest(
                    messages_to_retain=messages_to_retain,
                    messages=messages,
                )
            )
            return err or Response(status_code=200)
        except ValueError as e:
            return self._create_error_response(str(e), HTTPStatus.BAD_REQUEST)
        except Exception as e:
            logger.error(traceback.format_exc())
            return self._create_error_response(str(e), HTTPStatus.INTERNAL_SERVER_ERROR)

    async def _truncate_kv_cache_tokens(self, request: KVCacheTruncateTokensRequest) -> Response:
        """Handle :class:`KVCacheTruncateTokensRequest` — token-level truncate variant.

        Used by trace replay.

        Validates the parallel arrays, then posts one
        :class:`TruncateKVCacheRequest` per ``(prefix, keep)`` pair onto
        the executor's KV cache control queue.  Does not touch the chat
        template, the tokenizer, or the harmony adapter — the radix-tree
        lookup hashes the prefix bytes the caller already sent on a prior
        generation request.
        """
        try:
            prefixes = request.prefixes or []
            keeps = request.num_tokens_to_keep or []
            if len(prefixes) != len(keeps):
                return self._create_error_response(
                    f"len(prefixes)={len(prefixes)} != len(num_tokens_to_keep)={len(keeps)}",
                    HTTPStatus.BAD_REQUEST,
                )
            for i, (prefix, keep) in enumerate(zip(prefixes, keeps)):
                if keep < 0 or keep > len(prefix):
                    return self._create_error_response(
                        f"prefixes[{i}]: num_tokens_to_keep={keep} out of range [0, {len(prefix)}]",
                        HTTPStatus.BAD_REQUEST,
                    )

            for prefix, keep in zip(prefixes, keeps):
                # Only ``len(messages_to_retain)`` is read by
                # ``KVCacheManager.truncate_blocks`` (it uses the count as
                # the tokens-to-keep cap on the prefix walk), so the
                # contents of ``messages_to_retain`` are immaterial here.
                # Slicing ``prefix[:keep]`` keeps the values consistent
                # for any future consumer that decides to inspect them.
                err = self._put_or_unavailable(
                    TruncateKVCacheRequest(
                        messages_to_retain=list(prefix[:keep]),
                        messages=list(prefix),
                    )
                )
                if err is not None:
                    return err
            return Response(status_code=200)
        except Exception as e:
            logger.error(traceback.format_exc())
            return self._create_error_response(str(e), HTTPStatus.INTERNAL_SERVER_ERROR)
