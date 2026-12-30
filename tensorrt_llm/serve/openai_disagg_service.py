# Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

import asyncio
import json
import re
import time
from contextlib import AsyncExitStack, aclosing
from typing import AsyncGenerator, Callable, Optional

import aiohttp
import anyio
from fastapi import HTTPException

from tensorrt_llm._utils import get_global_steady_clock_now_in_seconds
from tensorrt_llm.llmapi.disagg_utils import (
    ConditionalDisaggConfig,
    DisaggServerConfig,
    ServerRole,
    check_output_length_prediction_schedule,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.serve import envs
from tensorrt_llm.serve.api.anthropic.protocol import (
    AnthropicCountTokensRequest,
    AnthropicCountTokensResponse,
)
from tensorrt_llm.serve.disagg_coordinator import (
    CoordinatorClient,
    DisaggCoordinator,
    context_cancellation_enabled,
)
from tensorrt_llm.serve.openai_client import OpenAIClient
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionRequest,
    CompletionResponse,
    DisaggregatedParams,
    DisaggScheduleStyle,
    ModelList,
    PromptTokensDetails,
    ResponsesRequest,
    ResponsesResponse,
    UCompletionRequest,
    UCompletionResponse,
    UsageInfo,
)
from tensorrt_llm.serve.openai_service import OpenAIService
from tensorrt_llm.serve.output_length_predictor import RECORD_FLUSH_S, OutputLengthPriority
from tensorrt_llm.serve.responses_utils import (
    ResponseHooks,
    UCompletionResponseOrGenerator,
    done_generator,
    guard_responses_stream,
    responses_done_generator,
    stream_error_event,
)
from tensorrt_llm.serve.router import (
    CoordinatorDelegatingRouter,
    KvCacheAwareRouter,
    Router,
    ServerPreparationPending,
)

# Public CTX finish reasons that require GEN even without a remote tail.
_GEN_PENDING_FINISH_REASONS = ("length", "not_finished")
_RAW_MEDIA_PART_TYPES = frozenset(
    (
        "image_url",
        "input_image",
        "video_url",
        "input_video",
        "audio_url",
        "input_audio",
        "image",
        "video",
        "audio",
        "image_embeds",
        "video_embeds",
        "prompt_embeds",
    )
)
_RAW_MEDIA_PART_KEYS = frozenset(
    (
        "image_url",
        "video_url",
        "audio_url",
        "input_audio",
        "image",
        "video",
        "audio",
        "image_embeds",
        "video_embeds",
        "prompt_embeds",
    )
)


def _obj_has_part(obj: object, part_types: frozenset[str], part_keys: frozenset[str]) -> bool:
    """Return True if a request content tree carries matching multimodal parts."""
    if obj is None or isinstance(obj, (str, bytes, int, float, bool)):
        return False
    if isinstance(obj, dict):
        ptype = obj.get("type")
        if isinstance(ptype, str) and ptype in part_types:
            return True
        for key in part_keys:
            if obj.get(key) is not None:
                return True
        if "content" in obj and _obj_has_part(obj["content"], part_types, part_keys):
            return True
        return False
    if isinstance(obj, (list, tuple)):
        return any(_obj_has_part(item, part_types, part_keys) for item in obj)
    ptype = getattr(obj, "type", None)
    if isinstance(ptype, str) and ptype in part_types:
        return True
    for key in part_keys:
        if getattr(obj, key, None) is not None:
            return True
    content = getattr(obj, "content", None)
    if content is not None and _obj_has_part(content, part_types, part_keys):
        return True
    return False


def _obj_has_raw_media(obj: object) -> bool:
    """Return True if a request content tree carries raw multimodal media parts."""
    return _obj_has_part(obj, _RAW_MEDIA_PART_TYPES, _RAW_MEDIA_PART_KEYS)


def _request_has_prompt_embeds(request: UCompletionRequest) -> bool:
    """Return True if a request carries prompt_embeds payloads."""
    if getattr(request, "prompt_embeds", None):
        return True
    pe_types = frozenset(("prompt_embeds",))
    messages = getattr(request, "messages", None)
    if messages and _obj_has_part(messages, pe_types, pe_types):
        return True
    inp = getattr(request, "input", None)
    if inp is not None and not isinstance(inp, str) and _obj_has_part(inp, pe_types, pe_types):
        return True
    return False


def _request_has_raw_media(request: UCompletionRequest) -> bool:
    """Return True if an OpenAI/Responses request carries raw or embedded multimodal media."""
    if getattr(request, "multi_modal_data", None):
        return True
    if getattr(request, "multi_modal_embeddings", None):
        return True
    if getattr(request, "prompt_embeds", None):
        return True
    if getattr(request, "media", None):
        return True
    messages = getattr(request, "messages", None)
    if messages and _obj_has_raw_media(messages):
        return True
    inp = getattr(request, "input", None)
    if inp is not None and not isinstance(inp, str) and _obj_has_raw_media(inp):
        return True
    return False


def _iter_router_server_infos(router: object) -> list[dict]:
    """Return cached ``/server_info`` dicts from a router or delegating wrapper."""
    if router is None:
        return []
    local = getattr(router, "_local", router)
    infos_fn = getattr(local, "server_infos", None)
    if callable(infos_fn):
        infos = infos_fn()
        if isinstance(infos, dict):
            return [v for v in infos.values() if isinstance(v, dict)]
    raw_infos = getattr(local, "_server_info", None)
    if isinstance(raw_infos, dict):
        return [v for v in raw_infos.values() if isinstance(v, dict)]
    return []


def _ctx_handoff_has_local_handles(params: Optional[DisaggregatedParams]) -> bool:
    """Return True if CTX disaggregated params carry node-local tensor handles."""
    if params is None:
        return False
    return bool(
        getattr(params, "multimodal_embedding_handles", None)
        or getattr(params, "mrope_position_ids_handle", None) is not None
        or getattr(params, "mrope_position_deltas_handle", None) is not None
    )


def _offload_gen_block_reuse_enabled(service: object) -> Optional[bool]:
    """Return whether GEN workers enable KV-cache block reuse, if known."""
    gen_infos = _iter_router_server_infos(getattr(service, "_gen_router", None))
    reported = [
        bool(info["kv_cache_enable_block_reuse"])
        for info in gen_infos
        if "kv_cache_enable_block_reuse" in info and info["kv_cache_enable_block_reuse"] is not None
    ]
    if reported:
        return any(reported)
    cfg = getattr(service, "_config", None)
    server_configs = getattr(cfg, "server_configs", None) or ()
    configured: list[bool] = []
    for sc in server_configs:
        if getattr(sc, "type", None) == "ctx":
            continue
        other = getattr(sc, "other_args", None) or {}
        kv_cfg = other.get("kv_cache_config") if isinstance(other, dict) else None
        if isinstance(kv_cfg, dict):
            if kv_cfg.get("enable_block_reuse") is not None:
                configured.append(bool(kv_cfg["enable_block_reuse"]))
        elif kv_cfg is not None:
            val = getattr(kv_cfg, "enable_block_reuse", None)
            if val is not None:
                configured.append(bool(val))
    if configured:
        return any(configured)
    return None


def _check_offload_multimodal_portable_ctx(
    service: object, request: UCompletionRequest
) -> Optional[str]:
    """Return a 400 rejection reason if offloaded GEN cannot take a portable CTX handoff."""
    if envs.TRTLLM_DISAGG_BENCHMARK_GEN_ONLY:
        return (
            "Raw multimodal media with gen-only bypass is not supported when "
            "offload_generation_frontend=True; disable gen-only bypass so context "
            "workers prefill raw media."
        )
    if getattr(getattr(service, "_config", None), "bounded_replay_on_generation", False):
        return (
            "Raw multimodal media with bounded_replay_on_generation is not supported "
            "when offload_generation_frontend=True."
        )
    if _request_has_prompt_embeds(request):
        return "prompt_embeds requests are not supported when offload_generation_frontend=True."
    gen_infos = _iter_router_server_infos(getattr(service, "_gen_router", None))
    ctx_infos = _iter_router_server_infos(getattr(service, "_ctx_router", None))
    if any(bool(info.get("use_mrope")) for info in (*gen_infos, *ctx_infos)):
        return (
            "Raw multimodal media requires mRoPE position state on decode, which "
            "cannot cross nodes when offload_generation_frontend=True."
        )
    if _offload_gen_block_reuse_enabled(service) is True:
        return (
            "Raw multimodal media cannot use a portable CTX handoff while generation "
            "KV-cache block reuse is enabled (multimodal content hashes are not "
            "forwarded to offloaded GEN). Disable kv_cache_config.enable_block_reuse "
            "on generation workers or disable offload_generation_frontend."
        )
    return None


def _declares_message_tools(message) -> bool:
    """Whether a chat message declares message-level tools.

    Message-level tools ride on a system message's ``tools`` key, as
    ``ChatCompletionRequest``'s tool_choice check and the serving extensions
    that support them read them.
    """
    return (
        isinstance(message, dict) and message.get("role") == "system" and bool(message.get("tools"))
    )


def _ctx_handoff_slots(response: UCompletionResponse) -> list:
    """The parts of a context response that carry the KV-cache handoff.

    ``choices`` for completions and chat; a Responses response carries it at the
    top level. Each exposes ``disaggregated_params`` and ``finish_reason``.
    """
    if isinstance(response, ResponsesResponse):
        return [response]
    return list(response.choices)


def _ctx_usage_info(response: UCompletionResponse) -> Optional[UsageInfo]:
    """The context phase's usage as the ``UsageInfo`` that ``ctx_usage`` expects.

    The Responses API reports ``ResponseUsage``; its cached count is one only
    the context phase can measure.
    """
    usage = getattr(response, "usage", None)
    if usage is None or isinstance(usage, UsageInfo):
        return usage
    cached = getattr(usage, "input_tokens_details", None)
    return UsageInfo(
        prompt_tokens=usage.input_tokens,
        completion_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        prompt_tokens_details=PromptTokensDetails(
            cached_tokens=getattr(cached, "cached_tokens", 0) or 0
        ),
    )


def _drop_ctx_handoff(response: UCompletionResponse) -> None:
    """Strip the handoff from a context response that goes to the client."""
    for slot in _ctx_handoff_slots(response):
        slot.disaggregated_params = None
    if isinstance(response, ResponsesResponse):
        response.prompt_token_ids = None
        response.prompt_token_ids_b64 = None
        response.finish_reason = None


class _SseErrorObserver:
    """Observe worker error events without changing the forwarded SSE bytes."""

    _EVENT_END = re.compile(rb"\r?\n\r?\n")
    _RESPONSE_TERMINALS = (b"response.completed", b"response.incomplete", b"response.failed")

    def __init__(self, *, responses_api: bool = False) -> None:
        """Retain only the incomplete event between network chunks."""
        self._pending = bytearray()
        self._scan_from = 0
        self._responses_api = responses_api
        self.completed = False

    def feed(self, chunk: str | bytes) -> bool:
        """Report a complete top-level error event in LF/CRLF worker SSE.

        Args:
            chunk: Original stream data, possibly splitting an event or UTF-8 character.

        Returns:
            Whether a complete event contains the worker's JSON error envelope.
        """
        self._pending.extend(chunk.encode("utf-8") if isinstance(chunk, str) else chunk)
        event_start = 0
        scan_from = self._scan_from
        found_error = False
        while match := self._EVENT_END.search(self._pending, scan_from):
            event = self._pending[event_start : match.start()]
            event_start = scan_from = match.end()
            data = b"\n".join(
                line[5:].removeprefix(b" ")
                for line in event.splitlines()
                if line.startswith(b"data:")
            )
            if data == b"[DONE]" and not self._responses_api:
                self.completed = True
                continue
            # Most events are ordinary deltas. Escaped JSON keys or values
            # still need decoding, even if the marker is not present verbatim.
            if b"\\" not in data and b'"error"' not in data:
                if not self._responses_api or not any(
                    tag in data for tag in self._RESPONSE_TERMINALS
                ):
                    continue
            try:
                payload = json.loads(data)
            except ValueError:
                continue
            if not isinstance(payload, dict):
                continue
            if self._responses_api and payload.get("type") in (
                "response.completed",
                "response.incomplete",
            ):
                self.completed = True
            found_error = isinstance(payload.get("error"), dict) or (
                self._responses_api and payload.get("type") in ("error", "response.failed")
            )
            if found_error:
                break
        # Compact once per feed, not once per event in a coalesced chunk.
        del self._pending[:event_start]
        # An early error leaves the tail unscanned. Otherwise only a split
        # delimiter needs revisiting; CRLF/CRLF has at most three prior bytes.
        self._scan_from = 0 if found_error else max(0, len(self._pending) - 3)
        return found_error


class _ContextCancellation:
    """Keep the CTX cancellation address across HTTP completion and GEN placement."""

    _DELIVERY_BUDGET_SECONDS = 10.0
    _ATTEMPT_TIMEOUT_SECONDS = 5.0

    def __init__(self, client: OpenAIClient) -> None:
        """Retain the control client without creating another resource owner.

        Args:
            client: Native HTTP context client with bounded control requests.
        """
        self._client = client
        self._server: str | None = None
        self._token: str | None = None
        self._stream_cleanup = AsyncExitStack()
        self._delivery: asyncio.Task[None] | None = None

    def add_stream_cleanup(
        self, source: AsyncGenerator[str | bytes, None], on_close: Callable[[], None]
    ) -> None:
        """Keep source cleanup active through wrappers that do not forward close.

        Args:
            source: Primed GEN stream that owns HTTP and router cleanup.
            on_close: Idempotent bookkeeping for a completed or abandoned stream.
        """
        self._stream_cleanup.callback(on_close)
        self._stream_cleanup.push_async_callback(source.aclose)

    async def reserve(self, server: str, request_id: int) -> str:
        """Obtain a submission identity, including a response racing with cancellation.

        Args:
            server: Selected context worker's shared HTTP address.
            request_id: Immutable context-first pairing ID.

        Returns:
            Single-use admission token, retained here for later cancellation.
        """
        self._server = server
        reservation = asyncio.create_task(
            self._client.reserve_context_cancellation(server, request_id)
        )
        try:
            self._token = await asyncio.shield(reservation)
        except asyncio.CancelledError:
            # Do not lose a late reservation response when cancellation wins the race.
            settled = asyncio.gather(reservation, return_exceptions=True)
            with anyio.CancelScope(shield=True):
                while not settled.done():
                    try:
                        await asyncio.shield(settled)
                    except asyncio.CancelledError:
                        # Direct Task.cancel() is independent of AnyIO scopes.
                        pass
            if not reservation.cancelled() and reservation.exception() is None:
                self._token = reservation.result()
            raise
        return self._token

    def discard_if_no_handoff(self, response: UCompletionResponse) -> None:
        """A verified CTX response without a published transfer needs no cancellation."""
        if all(
            slot.disaggregated_params.ctx_request_id is None
            for slot in _ctx_handoff_slots(response)
        ):
            self._token = None

    async def _deliver_cancellation(self) -> None:
        """Try idempotent delivery twice within one fixed ten-second control budget.

        A routing receipt does not confirm worker handling or physical retirement.
        On failure, the transfer timeout remains responsible for the logical
        transfer outcome; unresolved access remains owned through the quiescence
        grace and fail-close policy. The reservation window is not that bound.
        """
        deadline = asyncio.get_running_loop().time() + self._DELIVERY_BUDGET_SECONDS
        error: BaseException | None = None
        for _ in range(2):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            try:
                await asyncio.wait_for(
                    self._client.cancel_context_cancellation(self._server, self._token),
                    timeout=min(self._ATTEMPT_TIMEOUT_SECONDS, remaining),
                )
            except aiohttp.ClientResponseError as failure:
                error = failure
                if failure.status < 500:
                    break
            except (
                aiohttp.ClientConnectionError,
                aiohttp.ClientPayloadError,
                asyncio.TimeoutError,
            ) as failure:
                error = failure
            except (aiohttp.ClientError, ValueError) as failure:
                error = failure
                break
            else:
                self._token = None
                return
        logger.warning(
            f"Context cancellation delivery is unconfirmed ({type(error).__name__}); "
            "the transfer timeout and physical-quiescence grace/fail-close policy remain active"
        )

    def start_delivery(self) -> None:
        """Start one bounded CTX cancellation without waiting for its receipt."""
        if self._token is not None and self._delivery is None:
            self._delivery = asyncio.create_task(self._deliver_cancellation())

    async def cancel(self) -> None:
        """Share bounded cancellation delivery without resetting its budget.

        Delivery clears the token only after a routing receipt. Repeated caller
        cancellation cannot cancel delivery, reopen admission, or extend the
        worker's transfer or quiescence deadlines.
        """
        self.start_delivery()
        if self._delivery is None:
            return
        settled = asyncio.gather(self._delivery, return_exceptions=True)
        interrupted = False
        with anyio.CancelScope(shield=True):
            while not settled.done():
                try:
                    await asyncio.shield(settled)
                except asyncio.CancelledError:
                    # Direct Task.cancel() must not cancel shared delivery.
                    interrupted = True
        error = settled.result()[0]
        if isinstance(error, BaseException):
            logger.warning(
                f"Context cancellation delivery is unconfirmed ({type(error).__name__}); "
                "the transfer timeout and physical-quiescence grace/fail-close policy remain active"
            )
        if interrupted:
            raise asyncio.CancelledError

    async def stream(
        self,
        response: AsyncGenerator[str | bytes, None],
        responses_api: bool,
    ) -> AsyncGenerator[str | bytes | None, None]:
        """Own CTX cancellation until a returned stream completes or closes.

        Args:
            response: Existing GEN stream, which may not yet have sent its POST.
            responses_api: Whether to preserve Responses terminal-error framing.

        Yields:
            An initial private sentinel, then unchanged response frames.
        """
        observer = _SseErrorObserver(responses_api=responses_api)
        failed = False
        try:
            async with self._stream_cleanup, aclosing(response):
                # Prime cleanup before returning even when GEN has not sent its POST.
                yield None
                guarded = (
                    guard_responses_stream(response, stream_error_event)
                    if responses_api
                    else response
                )
                async with aclosing(guarded):
                    async for chunk in guarded:
                        failed = observer.feed(chunk) or failed
                        yield chunk
        finally:
            if failed or not observer.completed:
                await self.cancel()


class OpenAIDisaggregatedService(OpenAIService):
    def __init__(
        self,
        config: DisaggServerConfig,
        coordinator: "DisaggCoordinator",
        client_factory: Callable[[Router, ServerRole, int], OpenAIClient],
        req_timeout_secs: int = 180,
    ):
        # schedule_style may have been overridden (CLI -s, TLLM_DISAGG_SCHEDULE_STYLE) after parsing.
        check_output_length_prediction_schedule(config)
        self._config = config
        # The service drives the coordinator's ctx/gen routers uniformly, so serving
        # is identical whether the router is the real one (single-process) or a
        # delegating one that forwards placement to a remote coordinator (worker).
        self._coordinator = coordinator
        self._ctx_router = coordinator.ctx_router
        self._gen_router = coordinator.gen_router
        self._client_factory = client_factory
        self._req_timeout_secs = req_timeout_secs
        # Opt-in body-shrink for generation_only requests; see _get_gen_request.
        self._strip_gen_message_history = config.gen_strip_message_history
        # Opt-in: ask context workers to return prompt_token_ids as base64 int32.
        self._tokids_ctxbytes = config.gen_tokids_ctxbytes
        self._subagent_affinity_scope = config.subagent_affinity_scope
        # Generation priority from the predicted output length (output_length_prediction).
        self._output_length_priority: Optional[OutputLengthPriority] = None
        if config.output_length_prediction is not None:
            # A fleet worker whose generation placement goes through the coordinator gets the
            # prediction from /select, and reports replies in batches.
            remote = isinstance(coordinator, CoordinatorClient)
            self._output_length_priority = OutputLengthPriority(
                coordinator,
                config.output_length_prediction.predictor,
                via_select=remote and coordinator.enable_output_length_prediction_in_select(),
                record_flush_s=RECORD_FLUSH_S if remote else 0.0,
            )
            # Requests without a priority field (/v1/responses) are not predicted: a pooled
            # generation router seats them at the prior's priority.
            self._gen_router.set_unpredicted_priority(self._output_length_priority.prior_priority)
            logger.info(self._output_length_priority.startup_line())

        self._ctx_client = None
        self._gen_client = None
        self._schedule_style = DisaggScheduleStyle.CONTEXT_FIRST
        self.context_cancellation_enabled = context_cancellation_enabled(config)
        # Token counting is stateless and cheap, so it is spread over the
        # context workers round-robin rather than going through the router,
        # which would charge the pick against KV-cache-aware load accounting.
        self._count_tokens_rr_counter = 0
        self._models_rr_counter = 0

        match self._config.schedule_style:
            case "generation_first":
                self._send_disagg_request = self._send_disagg_request_gen_first
                self._schedule_style = DisaggScheduleStyle.GENERATION_FIRST
                logger.info(
                    f"Using generation first disagg schedule style, schedule_style: {self._config.schedule_style}"
                )
            case _:
                self._send_disagg_request = self._send_disagg_request_ctx_first
                self._schedule_style = DisaggScheduleStyle.CONTEXT_FIRST
                logger.info(
                    f"Using context first disagg schedule style, schedule_style: {self._config.schedule_style}"
                )

    async def openai_completion(
        self, request: CompletionRequest, hooks: Optional[ResponseHooks] = None
    ) -> UCompletionResponseOrGenerator:
        await self._require_ready()
        if getattr(request, "prompt_embeds", None) is not None:
            # A client error: the generic handler would report a ValueError as 500.
            raise HTTPException(
                status_code=400, detail="Disaggregated server does not support prompt_embeds"
            )
        if not isinstance(request.prompt, str):
            # Reject empty prompt lists explicitly so the router does not
            # index prompt[0] on an empty list.
            if isinstance(request.prompt, list) and len(request.prompt) == 0:
                raise ValueError("Disaggregated server does not support empty prompt list")
            # Check if it's a list and contains integers
            if type(request.prompt) is list and len(request.prompt) == 1:
                request.prompt = request.prompt[0]
            elif not isinstance(request.prompt, list) or not all(
                isinstance(x, int) for x in request.prompt
            ):
                raise ValueError(
                    "Disaggregated server currently only supports single string prompt or list of integers in request"
                )

        return await self._send_disagg_request(request, hooks)

    async def openai_chat_completion(
        self, request: UCompletionRequest, hooks: Optional[ResponseHooks] = None
    ) -> UCompletionResponseOrGenerator:
        await self._require_ready()
        return await self._send_disagg_request(request, hooks)

    async def _next_ctx_server(self) -> str:
        """A context worker, round-robin, for requests the proxy cannot serve."""
        if not await self.is_ready():
            raise RuntimeError("Cluster is not ready")
        servers = self._ctx_router.servers
        if not servers:
            raise RuntimeError("No context servers are available")
        server = servers[self._count_tokens_rr_counter % len(servers)]
        self._count_tokens_rr_counter += 1
        return server

    async def get_model(self) -> ModelList:
        """Report a generation worker's model and speculative decoding metadata."""
        if not await self.is_ready():
            raise RuntimeError("Cluster is not ready")
        servers = self._gen_router.servers
        if not servers:
            raise RuntimeError("No generation servers are available")
        server = servers[self._models_rr_counter % len(servers)]
        self._models_rr_counter += 1
        return await self._gen_client.get_json("v1/models", ModelList, server)

    async def anthropic_count_tokens(
        self, request: AnthropicCountTokensRequest
    ) -> AnthropicCountTokensResponse:
        """Forward count-tokens to a context worker with the real tokenizer.

        The disaggregated server holds no tokenizer of its own, so counting has
        to happen on a worker. Context workers are the ones that tokenize
        prompts, so the count they return is the one that will actually be used.
        """
        return await self._ctx_client.post_json(
            "v1/messages/count_tokens",
            request,
            AnthropicCountTokensResponse,
            await self._next_ctx_server(),
        )

    async def openai_responses(
        self, request: ResponsesRequest, hooks: Optional[ResponseHooks] = None
    ) -> UCompletionResponseOrGenerator:
        await self._require_ready()

        # Stored responses are per worker and unreachable through this proxy.
        if request.previous_response_id is not None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "'previous_response_id' is not supported on a disaggregated "
                    "server: responses are stored per worker and this request "
                    "may not reach the worker that holds it. Send the prior "
                    "turns in 'input' instead."
                ),
            )
        if "store" in request.model_fields_set and request.store:
            logger.warning_once(
                "'store' is ignored on a disaggregated server; nothing is persisted.",
                key="disagg_responses_store_ignored",
            )
        request.store = False
        # The generation worker must consume the prompt the context worker
        # prefilled, so only the context response may supply prompt ids.
        request.prompt_token_ids = None
        request.prompt_token_ids_b64 = None

        return await self._send_disagg_request(request, hooks)

    async def _send_disagg_request_ctx_first(
        self, request: UCompletionRequest, hooks: Optional[ResponseHooks] = None
    ) -> UCompletionResponseOrGenerator:
        cancellation = (
            _ContextCancellation(self._ctx_client) if self.context_cancellation_enabled else None
        )
        success = False
        try:
            response = await self._send_disagg_request_ctx_first_impl(request, hooks, cancellation)
            if cancellation is not None and request.stream:
                response = cancellation.stream(response, isinstance(request, ResponsesRequest))
                await response.__anext__()
            success = True
            return response
        finally:
            if not success and cancellation is not None:
                await cancellation.cancel()

    async def _send_disagg_request_ctx_first_impl(
        self,
        request: UCompletionRequest,
        hooks: Optional[ResponseHooks],
        cancellation: "_ContextCancellation | None",
    ) -> UCompletionResponseOrGenerator:
        """Run the existing context-first path with optional cancellation routing.

        Args:
            request: Original client request.
            hooks: Optional request timing/response callbacks.
            cancellation: Protected CTX control identity, or None for legacy behavior.

        Returns:
            Original CTX completion or existing GEN response/stream.
        """
        # ctx_response contains a http response with ContextPhaseParams attached after prefill compute is done
        bypass_conditional_gen_prefill = False
        offload_gen_enabled = bool(
            getattr(getattr(self, "_config", None), "offload_generation_frontend", False)
        )
        has_raw_media = offload_gen_enabled and _request_has_raw_media(request)
        if has_raw_media:
            rejection = _check_offload_multimodal_portable_ctx(self, request)
            if rejection is not None:
                raise HTTPException(status_code=400, detail=rejection)
            bypass_conditional_gen_prefill = self.conditional_disagg_config is not None

        arrival_time = self._get_arrival_time(hooks)
        if hooks:
            hooks.on_req_begin(request)
        # empty server means client decides which server to use
        ctx_server = None
        disagg_request_id = await self._coordinator.get_disagg_request_id()
        if hooks:
            hooks.on_disagg_request_id(disagg_request_id)
        # reserve a gen_server if conditional disagg is needed
        gen_placement_started_at = time.monotonic()
        if bypass_conditional_gen_prefill:
            gen_server, need_ctx = None, True
        else:
            gen_server, need_ctx = await self._check_conditional_disagg(request, disagg_request_id)
        # Context retries may replace disagg_request_id for the KV-transfer
        # handshake. Keep the ID used to reserve the generation server separate
        # so its coordinator-side load is released under the original key.
        gen_reservation_id = disagg_request_id if gen_server else None
        gen_reservation_owned = bool(gen_server)
        gen_reservation_req = request
        gen_renew_task = (
            self._gen_client.start_reservation_renewal(
                request, gen_reservation_id, started_at=gen_placement_started_at
            )
            if gen_server and gen_reservation_id is not None
            else None
        )
        try:
            benchmark_gen_only = await self._check_gen_only_disagg(request)
            need_ctx = need_ctx and not benchmark_gen_only
            ctx_response = None
            gen_req = request
            length_ticket = None
            if need_ctx:
                try:
                    # Mark ctx-dispatch start: arrival->here is the pre-ctx wait in the
                    # orchestrator/fleet (accept queue + event loop + pipeline).
                    if hooks:
                        hooks.on_ctx_dispatch(request)
                    ctx_req = self._get_ctx_request(request, disagg_request_id)
                    # ctx generator is empty
                    if cancellation is not None and not self._ctx_router.has_prepared_server:
                        raise ServerPreparationPending("No admitted CTX worker is available")
                    ctx_placement_started_at = time.monotonic()
                    ctx_server, _ = await self._ctx_router.get_next_server(
                        ctx_req, exclude_server=gen_server, req_id=disagg_request_id
                    )
                    if cancellation is not None:
                        ctx_renew_task = None
                        try:
                            # The delegated load lease spans both reserve and the CTX POST.
                            # send_request adopts the renewal even for non-streaming prefill.
                            if isinstance(self._ctx_router, CoordinatorDelegatingRouter):
                                ctx_renew_task = self._ctx_client.start_reservation_renewal(
                                    ctx_req, disagg_request_id, started_at=ctx_placement_started_at
                                )
                            ctx_req.disaggregated_params.context_cancellation_token = (
                                await cancellation.reserve(ctx_server, disagg_request_id)
                            )
                        except (Exception, asyncio.CancelledError):
                            # The HTTP client owns router cleanup only once send_request starts.
                            try:
                                if ctx_renew_task is not None:
                                    await self._ctx_client.stop_reservation_renewal(
                                        disagg_request_id, ctx_renew_task
                                    )
                            finally:
                                await self._ctx_router.finish_request(
                                    ctx_req, success=False, req_id=disagg_request_id
                                )
                            raise
                    ctx_response = await self._ctx_client.send_request(
                        ctx_req, server=ctx_server, hooks=hooks, req_id=disagg_request_id
                    )
                    await self._verify_ctx_response(ctx_response)
                    ctx_slot = _ctx_handoff_slots(ctx_response)[0]
                    ctx_response_disagg_params = ctx_slot.disaggregated_params
                    if cancellation is not None:
                        # Detokenization can report stop after the native CTX handoff was published.
                        cancellation.discard_if_no_handoff(ctx_response)
                    if offload_gen_enabled and has_raw_media:
                        ctx_pending_gen = (
                            ctx_response_disagg_params is not None
                            and ctx_response_disagg_params.remote_tail_start is not None
                        ) or ctx_slot.finish_reason in _GEN_PENDING_FINISH_REASONS
                        if ctx_pending_gen:
                            if _ctx_handoff_has_local_handles(ctx_response_disagg_params):
                                raise HTTPException(
                                    status_code=400,
                                    detail=(
                                        "CTX handoff carries node-local multimodal or mRoPE "
                                        "handles that cannot cross nodes when "
                                        "offload_generation_frontend=True."
                                    ),
                                )
                            has_auth_tokens = getattr(
                                ctx_response, "prompt_token_ids", None
                            ) is not None or (
                                not isinstance(request, CompletionRequest)
                                and bool(getattr(ctx_response, "prompt_token_ids_b64", None))
                            )
                            if not has_auth_tokens:
                                raise HTTPException(
                                    status_code=400,
                                    detail=(
                                        "CTX response did not return authoritative "
                                        "prompt_token_ids for portable multimodal handoff "
                                        "when offload_generation_frontend=True."
                                    ),
                                )
                    if ctx_response_disagg_params.disagg_request_id is not None:
                        disagg_request_id = ctx_response_disagg_params.disagg_request_id
                        if hooks:
                            hooks.on_disagg_request_id(disagg_request_id)
                    gen_req = self._get_gen_request(request, ctx_response, disagg_request_id)
                    if self._output_length_priority is not None:
                        # Before the generation placement, which orders by the priority it sets
                        # (or, in a fleet, predicts it in the same /select).
                        length_ticket = await self._output_length_priority.assign(
                            gen_req, placed_later=not gen_server
                        )
                except BaseException:
                    if gen_reservation_owned:
                        gen_reservation_owned = False
                        try:
                            await self._gen_client.stop_reservation_renewal(
                                gen_reservation_id, gen_renew_task
                            )
                        finally:
                            await self._gen_router.finish_request(
                                gen_reservation_req, success=False, req_id=gen_reservation_id
                            )
                        gen_renew_task = None
                    raise
            else:
                # When need_ctx=False the gen server handles full generation and
                # must not see client-supplied disaggregated handoff params. The
                # benchmark-only path above is the only trusted source here.
                if not benchmark_gen_only:
                    # Conditional routing already reserved this object. The
                    # HTTP client finishes by its identity, including on cancellation.
                    gen_req.disaggregated_params = None
                if self._output_length_priority is not None:
                    # No context phase, so no prompt length to predict from; a priority the
                    # client sent must not go ahead of the predicted ones.
                    self._output_length_priority.assign_prior(gen_req)
            self._strip_gen_subagent_affinity(gen_req)
            if ctx_response is None or self._need_gen(ctx_response):
                try:
                    if not gen_server:
                        if ctx_response is not None:
                            # A pooled generation router ages the request from its arrival and
                            # bounds its wait by the context servers' KV transfer timeout, which
                            # runs from here. Stamped again below to include this wait.
                            self._stamp_orig_elapsed(gen_req, arrival_time)
                        if (
                            ctx_response is not None
                            and self._output_length_priority is None
                            and isinstance(self._gen_router, CoordinatorDelegatingRouter)
                        ):
                            local = self._gen_router.local_generation_server(ctx_server)
                            if local is not None:
                                return await self._gen_client.send_request(
                                    gen_req, server=local, hooks=hooks, req_id=disagg_request_id
                                )
                        gen_placement_started_at = time.monotonic()
                        if cancellation is not None and isinstance(
                            self._gen_router, CoordinatorDelegatingRouter
                        ):
                            gen_server, gen_route_info = await self._gen_router.get_next_server(
                                gen_req,
                                exclude_server=ctx_server,
                                req_id=disagg_request_id,
                                on_cancel=cancellation.start_delivery,
                            )
                        else:
                            gen_server, gen_route_info = await self._gen_router.get_next_server(
                                gen_req, exclude_server=ctx_server, req_id=disagg_request_id
                            )
                        gen_reservation_id = disagg_request_id
                        gen_reservation_req = gen_req
                        gen_reservation_owned = True
                        if gen_req.stream:
                            gen_renew_task = self._gen_client.start_reservation_renewal(
                                gen_req, gen_reservation_id, started_at=gen_placement_started_at
                            )
                        if length_ticket is not None:
                            self._output_length_priority.placed(
                                length_ticket, gen_req, gen_route_info
                            )
                    self._stamp_orig_elapsed(gen_req, arrival_time)
                    # Hand reservation and renewal ownership to _gen_client.send_request.
                    gen_reservation_owned = False
                    gen_renew_task = None
                    gen_response = await self._gen_client.send_request(
                        gen_req, server=gen_server, hooks=hooks, req_id=gen_reservation_id
                    )
                except BaseException:
                    if length_ticket is not None:
                        # No reply will come: the coordinator drops the request's prediction row.
                        self._output_length_priority.abandon(length_ticket)
                    raise
                if length_ticket is not None:
                    if cancellation is not None and request.stream:
                        cancellation.add_stream_cleanup(
                            gen_response,
                            lambda: self._output_length_priority.abandon(length_ticket),
                        )
                    gen_response = self._output_length_priority.track(gen_response, length_ticket)
                return gen_response
            else:
                if length_ticket is not None:
                    self._output_length_priority.track(ctx_response, length_ticket)
                if gen_reservation_owned:
                    gen_reservation_owned = False
                    try:
                        await self._gen_client.stop_reservation_renewal(
                            gen_reservation_id, gen_renew_task
                        )
                    finally:
                        await self._gen_router.finish_request(
                            gen_reservation_req, req_id=gen_reservation_id
                        )
                    gen_renew_task = None
                if cancellation is not None:
                    # No generation worker will fetch a handoff published by CTX.
                    await cancellation.cancel()
                if hooks:
                    hooks.on_resp_done("", request, ctx_response)
                if request.stream:
                    # ctx client will never return a generator when streaming is requested
                    # make up for this by returning a done generator
                    if isinstance(ctx_response, ResponsesResponse):
                        # Responses has no "[DONE]"; replay the finished response.
                        return responses_done_generator(ctx_response)
                    return done_generator()
                return ctx_response
        except BaseException:
            if gen_reservation_owned:
                gen_reservation_owned = False
                try:
                    await self._gen_client.stop_reservation_renewal(
                        gen_reservation_id, gen_renew_task
                    )
                finally:
                    await self._gen_router.finish_request(
                        gen_reservation_req, success=False, req_id=gen_reservation_id
                    )
            raise

    @staticmethod
    def _get_arrival_time(hooks: Optional[ResponseHooks]) -> float:
        """The HTTP middleware's arrival stamp, else now, on its global steady clock."""
        arrival_time = getattr(hooks, "request_arrival_time", None)
        if isinstance(arrival_time, (int, float)) and arrival_time > 0:
            return float(arrival_time)
        return get_global_steady_clock_now_in_seconds()

    @staticmethod
    def _stamp_orig_elapsed(gen_req: UCompletionRequest, arrival_time: float) -> None:
        """A duration rather than a timestamp, so no cross-host clock sync is needed."""
        params = gen_req.disaggregated_params
        if params is None:
            return
        params.orig_elapsed_s = max(0.0, get_global_steady_clock_now_in_seconds() - arrival_time)

    def _need_gen(self, response: UCompletionResponse) -> bool:
        if response:
            slot = _ctx_handoff_slots(response)[0]
            params = slot.disaggregated_params
            if params is not None and params.remote_tail_start is not None:
                return True
            if slot.finish_reason not in _GEN_PENDING_FINISH_REASONS:
                _drop_ctx_handoff(response)
                return False
        return True

    def _get_ctx_request(
        self, request: UCompletionRequest, disagg_request_id: Optional[int]
    ) -> UCompletionRequest:
        update = {
            "disaggregated_params": DisaggregatedParams(
                request_type="context_only",
                disagg_request_id=disagg_request_id,
                schedule_style=self._schedule_style,
                return_prompt_token_ids_b64=self._tokids_ctxbytes,
            ),
            "stream": False,
            "stream_options": None,
        }
        # Isolate context affinity from the generation request's shallow copy.
        if request.conversation_params is not None:
            update["conversation_params"] = request.conversation_params.model_copy()
        ctx_request = request.model_copy(update=update)
        return ctx_request

    def _strip_gen_subagent_affinity(self, gen_req: UCompletionRequest) -> None:
        """Keep generation parent affinity only for the "both" scope."""
        if self._subagent_affinity_scope == "both":
            return
        if gen_req.conversation_params is not None:
            gen_req.conversation_params.subagent_affinity_id = None

    def _get_gen_request(
        self,
        request: UCompletionRequest,
        ctx_response: Optional[UCompletionResponse],
        disagg_request_id: Optional[int],
        ctx_server_info: Optional[dict] = None,
    ) -> UCompletionRequest:
        if ctx_response:
            params = _ctx_handoff_slots(ctx_response)[0].disaggregated_params.model_copy()
            # The token belongs to CTX. GEN must not receive even a null token:
            # older workers reject unknown fields, and the client sends fields set by CTX.
            params.context_cancellation_token = None
            params.model_fields_set.discard("context_cancellation_token")
            request.disaggregated_params = params
            request.disaggregated_params.request_type = "generation_only"
            request.disaggregated_params.schedule_style = self._schedule_style
            request.disaggregated_params.ctx_usage = _ctx_usage_info(ctx_response)
            # Replace the string prompt with prompt_tokens_ids
            if isinstance(request, CompletionRequest):
                request.prompt = ctx_response.prompt_token_ids
            elif isinstance(request, (ChatCompletionRequest, ResponsesRequest)):
                # Relay the base64 token-id string verbatim (no int-list
                # materialization on the orchestrator loop), else the int array.
                if (
                    isinstance(ctx_response, (ChatCompletionResponse, ResponsesResponse))
                    and ctx_response.prompt_token_ids_b64 is not None
                ):
                    request.prompt_token_ids = None
                    request.prompt_token_ids_b64 = ctx_response.prompt_token_ids_b64
                else:
                    request.prompt_token_ids_b64 = None
                    request.prompt_token_ids = ctx_response.prompt_token_ids
                # Opt-in: drop conversation history so the gen worker doesn't
                # re-parse the full conversation JSON (dominates its GIL at high
                # concurrency). It uses prompt_token_ids and only reads the last
                # message and the tools. Request-level tools are preserved, and
                # so are the system messages that declare message-level tools:
                # the gen worker parses those tools' calls and checks
                # tool_choice against them. Config-gated because it's unsafe
                # for harmony/multimodal workers (model type is fixed per deploy).
                if (
                    self._strip_gen_message_history
                    and isinstance(request, ChatCompletionRequest)
                    and request.messages
                    and len(request.messages) > 1
                ):
                    request.messages = [
                        message
                        for message in request.messages[:-1]
                        if _declares_message_tools(message)
                    ] + request.messages[-1:]
        else:
            # no ctx response, it's either a generation-only request or a generation-first disagg request
            request.disaggregated_params = DisaggregatedParams(
                request_type="generation_only",
                ctx_request_id=disagg_request_id,
                disagg_request_id=disagg_request_id,
                schedule_style=self._schedule_style,
            )
        if ctx_server_info and "server_info" in ctx_server_info:
            disaggregated_params = ctx_server_info["server_info"].get("disaggregated_params", {})
            if disaggregated_params:
                # ctx_info_endpoint from get_disaggregated_params() is a list;
                # the Pydantic model expects a single str.
                ep = disaggregated_params.get("ctx_info_endpoint")
                if isinstance(ep, list) and ep:
                    disaggregated_params = {**disaggregated_params, "ctx_info_endpoint": ep[0]}
                request.disaggregated_params = request.disaggregated_params.model_copy(
                    update=disaggregated_params
                )

        request.disaggregated_params.disagg_request_id = disagg_request_id
        return request

    async def _check_conditional_disagg(self, request: UCompletionRequest, req_id: int) -> bool:
        if self.conditional_disagg_config:
            local_gen_router = (
                self._gen_router._local
                if isinstance(self._gen_router, CoordinatorDelegatingRouter)
                else self._gen_router
            )
            if not isinstance(local_gen_router, KvCacheAwareRouter):
                raise TypeError(
                    "conditional disaggregation requires a KV-cache-aware generation router"
                )
            # Query kv cache status and select a best gen_server.
            # The server is reserved for generation request
            gen_server, info = await self._gen_router.get_next_server(request, req_id=req_id)
            match_length = info["match_length"]
            total_length = info["num_tokens"]
            # V4.1 remote-tail deployments can safely prefill a short cold
            # request entirely on generation. Preserve the existing cold-miss
            # policy for every other deployment.
            cold_miss_requires_context = (
                match_length == 0 and not self._config.bounded_replay_on_generation
            )
            need_ctx_decision = (
                cold_miss_requires_context
                or total_length - match_length
                > self.conditional_disagg_config.max_local_prefill_length
            )
            # Visibility hook for verifying bypass triggers in disagg deployments.
            logger.debug(
                f"[conditional_disagg] gen={gen_server} match={match_length} "
                f"total={total_length} residual={total_length - match_length} "
                f"max_local_prefill_length="
                f"{self.conditional_disagg_config.max_local_prefill_length} "
                f"→ need_ctx={need_ctx_decision}"
            )
            return gen_server, need_ctx_decision
        return None, True

    async def _check_gen_only_disagg(self, request: UCompletionRequest) -> bool:
        if envs.TRTLLM_DISAGG_BENCHMARK_GEN_ONLY:
            # Hard-code first token, ctx_request_id for testing
            request.disaggregated_params = DisaggregatedParams(
                request_type="generation_only",
                first_gen_tokens=[7],
                ctx_request_id=1,
                encoded_opaque_state=None,
                draft_tokens=None,
            )
            request.ignore_eos = True
            return True
        return False

    async def _require_ready(self) -> None:
        if not await self.is_ready():
            if self.context_cancellation_enabled and not self._ctx_router.has_prepared_server:
                raise ServerPreparationPending("No admitted CTX worker is available")
            raise RuntimeError("Cluster is not ready")

    async def is_ready(self) -> bool:
        # Per-request readiness gate for the /v1/ handlers (the server's /health
        # and /cluster_info hook the coordinator directly). Cluster topology
        # (cluster_info) is the coordinator's concern, not the request service's.
        return await self._coordinator.is_ready()

    @property
    def conditional_disagg_config(self) -> Optional[ConditionalDisaggConfig]:
        return self._config.conditional_disagg_config

    async def setup(self) -> None:
        # Build the request-sending clients from the coordinator's routers and share
        # them with the coordinator service so its readiness checks use the same pool.
        self._ctx_client = self._client_factory(
            self._ctx_router, ServerRole.CONTEXT, self._config.max_retries
        )
        self._gen_client = self._client_factory(
            self._gen_router, ServerRole.GENERATION, self._config.max_retries
        )
        if hasattr(self._coordinator, "set_clients"):
            self._coordinator.set_clients(self._ctx_client, self._gen_client)
        await self._coordinator.start()

    async def teardown(self) -> None:
        await self._ctx_client.shutdown()
        await self._gen_client.shutdown()
        await self._coordinator.stop()

    async def _verify_ctx_response(self, ctx_response: UCompletionResponse) -> None:
        if ctx_response:
            for idx, choice in enumerate(_ctx_handoff_slots(ctx_response)):
                if choice.disaggregated_params is None:
                    raise ValueError(
                        f"Context server choice {idx} did not return disaggregated params."
                        f" finish_reason={choice.finish_reason!r}"
                    )
                # Native EOS can finish without publishing a handoff. Require its
                # identifiers only when GEN will consume it.
                remote_tail = choice.disaggregated_params.remote_tail_start is not None
                if choice.finish_reason in _GEN_PENDING_FINISH_REASONS or remote_tail:
                    if choice.disaggregated_params.ctx_request_id is None:
                        raise ValueError(
                            f"Invalid disaggregated params: ctx_request_id is None for choice {idx}."
                            f" finish_reason={choice.finish_reason!r},"
                            f" disagg_request_id={choice.disaggregated_params.disagg_request_id!r}"
                        )
                    if choice.disaggregated_params.disagg_request_id is None:
                        raise ValueError(
                            f"Invalid disaggregated params: disagg_request_id is None for choice {idx}."
                            f" finish_reason={choice.finish_reason!r},"
                            f" ctx_request_id={choice.disaggregated_params.ctx_request_id!r}"
                        )
            return ctx_response

    async def _send_disagg_request_gen_first(
        self, request: UCompletionRequest, hooks: Optional[ResponseHooks] = None
    ) -> UCompletionResponseOrGenerator:
        if getattr(
            getattr(self, "_config", None), "offload_generation_frontend", False
        ) and _request_has_raw_media(request):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Raw multimodal media on generation_first requests is not supported "
                    "when offload_generation_frontend=True; use context_first disaggregation."
                ),
            )
        if hooks:
            hooks.on_req_begin(request)
        # empty server means client decides which server to use
        need_ctx = not (await self._check_gen_only_disagg(request))
        ctx_server, gen_server = None, None
        ctx_server_info = None
        ctx_req, gen_req = None, None
        # Single-issuer disagg id (see _send_disagg_request_ctx_first): fetch from
        # the coordinator so fleet workers never mint colliding ids.
        disagg_request_id = await self._coordinator.get_disagg_request_id()
        if hooks:
            hooks.on_disagg_request_id(disagg_request_id)
        if need_ctx:
            # arrival->here = pre-ctx wait in the orchestrator/fleet.
            if hooks:
                hooks.on_ctx_dispatch(request)
            ctx_req = self._get_ctx_request(request, disagg_request_id)
            ctx_server, ctx_server_info = await self._ctx_router.get_next_server(
                ctx_req, req_id=disagg_request_id
            )
        try:
            # Routing can tokenize the prompt. Forward only the prompt fields,
            # keeping GEN streaming, affinity and disaggregation settings separate.
            if isinstance(ctx_req, CompletionRequest):
                assert isinstance(request, CompletionRequest)
                request.prompt = ctx_req.prompt
            elif ctx_req is not None:
                assert isinstance(request, (ChatCompletionRequest, ResponsesRequest))
                request.prompt_token_ids = ctx_req.prompt_token_ids
                request.prompt_token_ids_b64 = ctx_req.prompt_token_ids_b64
            gen_req = self._get_gen_request(
                request,
                ctx_response=None,
                disagg_request_id=disagg_request_id,
                ctx_server_info=ctx_server_info,
            )
            self._strip_gen_subagent_affinity(gen_req)
        except (Exception, asyncio.CancelledError):
            if ctx_req is not None:
                await self._ctx_router.finish_request(
                    ctx_req, success=False, req_id=disagg_request_id
                )
            raise
        # No orig_elapsed_s before the context phase: GEN admission keeps it FCFS.

        if not need_ctx:
            return await self._gen_client.send_request(
                gen_req, server=gen_server, hooks=hooks, req_id=disagg_request_id
            )

        if request.stream:
            # For streaming gen_first requests, the gen client returns a lazy
            # async generator whose HTTP POST only fires when iterated. The ctx
            # server blocks waiting for the gen server's rx session (gen_first
            # protocol). Using asyncio.gather would deadlock: ctx waits for gen
            # server, but gen POST is deferred until the generator is consumed,
            # and the generator isn't consumed until gather returns.
            #
            # Fix: eagerly start consuming the gen generator in a background
            # task so the HTTP POST fires, then pipe chunks through a queue.
            try:
                gen_response = await self._gen_client.send_request(
                    gen_req, server=gen_server, hooks=hooks, req_id=disagg_request_id
                )
            except (Exception, asyncio.CancelledError):
                # No context task owns the context reservation yet (e.g. a pooled
                # generation router found no seat): release it here.
                await self._ctx_router.finish_request(
                    ctx_req, success=False, req_id=disagg_request_id
                )
                raise

            queue: asyncio.Queue = asyncio.Queue()
            gen_error: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            error_observer = _SseErrorObserver(responses_api=isinstance(request, ResponsesRequest))

            async def _consume_gen():
                try:
                    async for chunk in gen_response:
                        await queue.put(chunk)
                        if not gen_error.done() and error_observer.feed(chunk):
                            gen_error.set_result(None)
                finally:
                    queue.put_nowait(None)  # sentinel; the task retains any error

            consume_task: asyncio.Task = asyncio.create_task(_consume_gen())
            ctx_task = asyncio.create_task(
                self._ctx_client.send_request(
                    ctx_req,
                    server=ctx_server,
                    hooks=hooks,
                    req_id=disagg_request_id,
                )
            )
            tasks = (ctx_task, consume_task)

            async def _close_gen_response() -> None:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                try:
                    # Drain without replacing the error that triggered cleanup.
                    await asyncio.gather(*tasks, return_exceptions=True)
                finally:
                    # Cancellation can occur before _consume_gen ever starts,
                    # so waiting for its task does not necessarily close GEN.
                    await gen_response.aclose()

            try:
                completed, _ = await asyncio.wait(
                    (*tasks, gen_error), return_when=asyncio.FIRST_COMPLETED
                )
                if ctx_task in completed:
                    ctx_task.result()
                if consume_task in completed:
                    consume_task.result()
                if gen_error.done() and not ctx_task.done():
                    # In-band failure closes CTX, but the original GEN error
                    # stream still belongs to the caller, including its [DONE].
                    ctx_task.cancel()
                    await asyncio.gather(ctx_task, return_exceptions=True)
                    if not ctx_task.cancelled():
                        ctx_task.result()
                else:
                    # Normal GEN completion does not replace the CTX result.
                    await ctx_task
            except (Exception, asyncio.CancelledError):
                await _close_gen_response()
                raise
            finally:
                gen_error.cancel()

            async def _yield_from_queue():
                try:
                    # Prime the cleanup scope before giving ownership to callers.
                    yield None
                    while True:
                        item = await queue.get()
                        if item is None:
                            await consume_task
                            break
                        yield item
                finally:
                    await _close_gen_response()

            response = _yield_from_queue()
            await response.__anext__()
            return response
        else:
            ctx_task = asyncio.create_task(
                self._ctx_client.send_request(
                    ctx_req, server=ctx_server, hooks=hooks, req_id=disagg_request_id
                )
            )
            gen_task = asyncio.create_task(
                self._gen_client.send_request(
                    gen_req, server=gen_server, hooks=hooks, req_id=disagg_request_id
                )
            )
            tasks = (ctx_task, gen_task)
            try:
                completed, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                if gen_task in completed and ctx_task not in completed:
                    # Preserve prompt GEN failure reporting while CTX is still waiting.
                    gen_task.result()
                try:
                    # Keep caller cancellation distinct from a CTX cleanup error.
                    # The outer finally still cancels and drains pending work.
                    await asyncio.shield(ctx_task)
                except Exception as ctx_error:
                    if (
                        not gen_task.done()
                        or gen_task.cancelled()
                        or gen_task.exception() is not None
                    ):
                        raise
                    gen_response = gen_task.result()
                    if not isinstance(
                        gen_response,
                        (CompletionResponse, ChatCompletionResponse, ResponsesResponse),
                    ):
                        raise
                    # Keep the completed response and its original finish reason;
                    # HTTP outcome handling does not settle physical KV ownership.
                    logger.warning(
                        "CTX request %s failed after GEN returned a complete response: %s",
                        disagg_request_id,
                        ctx_error,
                    )
                    return gen_response
                return await gen_task
            finally:
                # Closing the HTTP leg requests worker cancellation. It does not
                # authorize reuse of KV memory still owned by a physical transfer.
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
