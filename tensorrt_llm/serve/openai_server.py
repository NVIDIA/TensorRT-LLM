#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import array
import asyncio
import base64
import functools
import json
import os
import re
import signal
import socket
import stat as stat_module
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import (TYPE_CHECKING, Annotated, Any, AsyncGenerator,
                    AsyncIterator, Callable, Dict, List, Optional, Tuple,
                    TypeVar, Union, cast)

import torch
import uvicorn
from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (FileResponse, JSONResponse, Response,
                               StreamingResponse)
from pydantic import ValidationError
from starlette.routing import Mount
from transformers import AutoProcessor
from typing_extensions import TypeIs

from tensorrt_llm._startup import _StartupTimer
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm._utils import EnergyMonitor
from tensorrt_llm.checkpoint_format import CheckpointFormat
# yapf: disable
from tensorrt_llm.executor import CppExecutorError
from tensorrt_llm.executor.context_cancellation import \
    ContextReservationCapacityError
from tensorrt_llm.executor.request import (PROFILE_ALREADY_IN_PROGRESS,
                                           PROFILE_START_TIMEOUT,
                                           PROFILE_STOP_TIMEOUT, PostprocArgs,
                                           PostprocParams)
from tensorrt_llm.executor.rpc import RPCError
from tensorrt_llm.executor.utils import (CONTEXT_LENGTH_EXCEEDED_CODE,
                                         is_context_length_exceeded_message)
from tensorrt_llm.inputs import prompt_inputs
from tensorrt_llm.inputs.data import TokensPrompt
from tensorrt_llm.inputs.media_io import (BaseMediaIO,
                                          log_allowed_local_media_path)
from tensorrt_llm.inputs.multimodal import (MultimodalServerConfig,
                                            _validate_media_io_kwargs)
from tensorrt_llm.inputs.prefix_token_cache import tokenization_routing_key
from tensorrt_llm.inputs.prompt_embeds import prebuild_prompt_embeds
from tensorrt_llm.inputs.registry import (BaseMultimodalInputProcessor,
                                          DefaultInputProcessor)
from tensorrt_llm.inputs.utils import ConversationMessage
from tensorrt_llm.llmapi import DisaggregatedParams as LlmDisaggregatedParams
from tensorrt_llm.llmapi import MultimodalEncoder, SchedulingParams, tracing
from tensorrt_llm.llmapi.async_llm import AsyncLLM
from tensorrt_llm.llmapi.disagg_utils import (DisaggClusterConfig,
                                              MetadataServerConfig, ServerRole)
from tensorrt_llm.llmapi.llm import LLM, PreprocessedInputs, RequestOutput
from tensorrt_llm.llmapi.reasoning_parser import ReasoningParserFactory
from tensorrt_llm.llmapi.thinking_budget import \
    add_thinking_budget_logits_processor
from tensorrt_llm.logger import logger
from tensorrt_llm.media.encoding import image_to_bytes
from tensorrt_llm.media.tensor_payload import is_tensor_format
from tensorrt_llm.metrics.collector import MetricsCollector
from tensorrt_llm.metrics.perf import PerfMetricsCollector
from tensorrt_llm.metrics.perf_utils import (_record_input_processing,
                                             _start_input_processing,
                                             _time_input_processing)
from tensorrt_llm.runtime.kv_cache_hash import \
    get_effective_kv_cache_event_hash_algo
from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams
from tensorrt_llm.serve import envs
from tensorrt_llm.serve._base.msgspec_route import _MsgspecRoute
from tensorrt_llm.serve._base.routing import ServerCapabilities, attach_routers
from tensorrt_llm.serve._frontend_processes import (_frontend_affinity_ports,
                                                    _frontend_ready_timeout_s)
from tensorrt_llm.serve._perf_metrics_config import resolve_perf_metrics_config
from tensorrt_llm.serve._visual_gen_errors import \
    render_visual_gen_validation_error
from tensorrt_llm.serve.anthropic_adapter import (
    AnthropicRequestError, AnthropicResponseError,
    anthropic_chat_error_response, anthropic_error_response,
    convert_anthropic_count_tokens_request, convert_anthropic_request,
    convert_chat_response, reframe_openai_stream, wait_for_stream_start)
from tensorrt_llm.serve.anthropic_batches import (AnthropicBatchStore,
                                                  BatchStoreFullError,
                                                  results_to_jsonl)
from tensorrt_llm.serve.anthropic_protocol import (AnthropicBatchDeleteResponse,
                                                   AnthropicBatchList,
                                                   AnthropicCountTokensRequest,
                                                   AnthropicCountTokensResponse,
                                                   AnthropicCreateBatchRequest,
                                                   AnthropicMessagesRequest)
from tensorrt_llm.serve.api.ops.system.serving import SystemServing
from tensorrt_llm.serve.chat_tokenization import tokenize_harmony_chat_request
from tensorrt_llm.serve.chat_utils import (load_chat_template,
                                           parse_chat_messages_coroutines,
                                           resolve_top_level_model_type)
from tensorrt_llm.serve.cluster_storage import create_cluster_storage_client
from tensorrt_llm.serve.conversation_id import (get_request_conversation_id,
                                                resolve_request_conversation_id)
from tensorrt_llm.serve.decision.routes import mount_decision_endpoints
from tensorrt_llm.serve.disagg_auth import (
    CONTEXT_PROBE_HEADER, build_context_cancellation_headers,
    context_cancellation_submission_payload,
    is_context_only_disagg_params, redact_response_opaque_state,
    redact_validation_error, request_requires_internal_disagg_auth,
    sanitize_opaque_state_text, validate_context_cancellation_auth,
    validate_context_probe, validate_internal_disagg_request,
    validate_subagent_affinity)
from tensorrt_llm.serve.disagg_auto_scaling import DisaggClusterWorker
from tensorrt_llm.serve.encode_batcher import (EncodeBatcher, InputTooLongError,
                                               QueueFullError)
from tensorrt_llm.serve.metadata_server import create_metadata_server
from tensorrt_llm.serve.middleware.register import register_middlewares
from tensorrt_llm.serve.multi_frontend import (FORWARDED_ROUTES,
                                               AttachedFrontendWatchdog,
                                               LauncherForwarder,
                                               MultiFrontendServing,
                                               SharedClockOffset,
                                               follow_clock_offset)
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionNamedToolChoiceParam, ChatCompletionRequest,
    ChatCompletionResponse, ChatCompletionResponseChoice,
    ChatCompletionToolsParam, ChatMessage, CompletionRequest,
    CompletionResponse, CompletionResponseChoice,
    EmbeddingRequest, EmbeddingResponse,
    EmbeddingResponseData, EmbeddingUsageInfo, ErrorResponse, ImageEditRequest,
    ImageGenerationRequest, ImageGenerationResponse, ImageObject,
    MemoryUpdateRequest, PromptTokensDetails,
    RerankDocument, RerankRequest, RerankResponse, RerankResult,
    RerankUsageInfo, RerankV2Request, RerankV2Response, RerankV2Result,
    ResponseFormat, ResponsesRequest, ResponsesResponse,
    RuntimeMemoryUpdateRequest, StartProfileRequest, TokenizeRequest,
    TokenizeResponse, UpdateWeightsRequest, UsageInfo, VideoGenerationRequest,
    _response_format_to_guided_decoding_params,
    ensure_request_chat_template_allowed, to_llm_conversation_params,
    to_llm_disaggregated_params)
from tensorrt_llm.serve.openai_protocol.control import (ContextCancellationRequest,
                                                        ContextCancellationReservationRequest)
from tensorrt_llm.serve.openai_video_routes import _VideoRoutesMixin
from tensorrt_llm.serve.perf_metrics import (PerfMetricsJsonlWriter,
                                             _input_processing_context,
                                             build_request_metrics_record)
from tensorrt_llm.serve.postprocess_handlers import (
    ChatCompletionPostprocArgs, ChatPostprocArgs, CompletionPostprocArgs,
    PostprocStrategy, ResponsesAPIPostprocArgs, chat_harmony_post_processor,
    chat_harmony_streaming_post_processor, chat_response_post_processor,
    chat_stream_post_processor, completion_response_post_processor,
    completion_stream_post_processor, responses_api_post_processor,
    responses_api_streaming_post_processor, select_postproc_strategy)
from tensorrt_llm.serve.prompt_embeds import (DISABLED_MESSAGE,
                                              ChatPromptEmbedsPart,
                                              decode_prompt_embeds,
                                              has_prompt_embeds_parts,
                                              model_hidden_size,
                                              prompt_embeds_max_bytes,
                                              raw_body_has_prompt_embeds)
from tensorrt_llm.serve.render import (HarmonyConversionError, RenderResources,
                                       UnsupportedRenderError,
                                       mount_render_endpoints,
                                       prefer_native_ids_for_chat,
                                       prepare_chat_request,
                                       prompt_tokens_excluded_from_usage,
                                       render_chat, render_chat_for_length,
                                       render_conversation_with_media,
                                       resource_continuation,
                                       resource_tokenizer,
                                       splice_chat_prompt_embeds)
from tensorrt_llm.serve.reranker import (Qwen3RerankInputBuilder,
                                         rerank_probability)
from tensorrt_llm.serve.responses_utils import (ClosingStreamingResponse,
                                                ConversationHistoryStore,
                                                ResponsesStreamingProcessor)
from tensorrt_llm.serve.responses_utils import \
    create_response as responses_api_create_response
from tensorrt_llm.serve.responses_utils import (guard_responses_stream,
                                                keep_responses_stream_alive)
from tensorrt_llm.serve.responses_utils import \
    request_preprocess as responses_api_request_preprocess
from tensorrt_llm.serve.responses_web_search import web_search_rejection_reason
from tensorrt_llm.serve.rl_control_auth import validate_rl_control_request
from tensorrt_llm.serve.runtime_control_auth import (
    RuntimeControlReplayCache, validate_runtime_control_request)
from tensorrt_llm.serve.serving_extensions import (get_serving_extension,
                                                   load_builtin_extensions)
from tensorrt_llm.serve.tokenization_owners import (TokenizationOwners,
                                                    start_tokenization_owners)
from tensorrt_llm.serve.tool_parser.tool_parser_factory import ToolParserFactory
from tensorrt_llm.serve.visual_gen_metrics import (
    build_visual_gen_server_timings, build_visual_gen_timing_headers)
from tensorrt_llm.serve.visual_gen_utils import (check_path_response_policy,
                                                 parse_visual_gen_params,
                                                 path_response_is_disabled,
                                                 request_reads_files)
from tensorrt_llm.usage import TerminalOutcome, record_termination_observation
from tensorrt_llm.version import __version__ as VERSION

from .._utils import (AdjustedSteadyClock,
                      get_global_steady_clock_now_in_seconds, nvtx_mark,
                      set_prometheus_multiproc_dir)
from ._telemetry import create_uvicorn_server, serve_uvicorn
from .harmony_adapter import HarmonyAdapter, get_harmony_adapter

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen import VisualGen, VisualGenParams
    from tensorrt_llm.visual_gen.output import VisualGenOutput
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult


def _preprocess_in_conversation(
        routing_id: Optional[str],
        preprocess_fn: Callable[[], PreprocessedInputs]) -> PreprocessedInputs:
    """Run ``preprocess_fn`` with its prompt tagged as conversation ``routing_id``."""
    with tokenization_routing_key(routing_id):
        return preprocess_fn()


def _prompt_token_count(promise: Any) -> int:
    """Return prompt token count without materializing a Python int list from an int32 buffer."""
    gen_req = getattr(promise, "_generation_request", None)
    if gen_req is None:
        gen_res = getattr(promise, "_generation_result", None)
        gen_req = getattr(gen_res, "_generation_request", None)
    if gen_req is not None:
        num = getattr(gen_req, "num_prompt_tokens", None)
        if isinstance(num, int):
            return num
    return len(promise.prompt_token_ids)


def _is_visual_gen_instance(obj: object) -> TypeIs["VisualGen"]:
    """isinstance(obj, VisualGen) without importing the visual_gen tree.

    Probes the module that defines the class, not the (lazily loaded)
    package: a process that only imported config leaves like
    tensorrt_llm.visual_gen.args has the package in sys.modules, but
    reading VisualGen off it would import the whole runtime tree via
    __getattr__. If the defining module was never imported, obj cannot
    be a VisualGen instance, so the LLM serving path never pays the
    visual_gen import cost.
    """
    visual_gen = sys.modules.get("tensorrt_llm.visual_gen.visual_gen")
    return visual_gen is not None and isinstance(obj, visual_gen.VisualGen)

# yapf: enable

TIMEOUT_KEEP_ALIVE = 5  # seconds.

_warned_unresolvable_thinking = False


def _warn_unresolvable_thinking_once(reasoning_parser: str) -> None:
    """Warn when a generation worker cannot learn the reasoning mode.

    Nothing was rendered here and the context worker relayed no value, so
    every request on this deployment is parsed in a possibly wrong mode with
    nothing in the response saying so. Reachable via a rolling upgrade where
    the context worker predates `resolved_thinking`, a hand-crafted
    `generation_only` request, or an orchestration path that does not go
    through `_get_ctx_request`.
    """
    global _warned_unresolvable_thinking
    if _warned_unresolvable_thinking:
        return
    _warned_unresolvable_thinking = True
    logger.warning(
        f"Reasoning parser {reasoning_parser!r} resolves its mode from the "
        "rendered prompt, but this request had neither a rendered prompt nor "
        "a relayed mode from a context worker. Reasoning content will not be "
        "separated correctly. Check that the context worker is running a "
        "build that relays 'resolved_thinking'.")


def _validate_required_tool_grammar_request(
        request: ChatCompletionRequest,
        sampling_params: SamplingParams,
        *,
        guided_decoding_backend: Optional[str],
        tool_parser: Optional[str],
        reasoning_parser: Optional[str],
        has_dynamic_tools: bool = False) -> None:
    """Validate inputs for mandatory tool-call grammar construction."""
    if guided_decoding_backend != "xgrammar":
        raise ValueError("Required tool grammars need the xgrammar backend.")
    if not tool_parser:
        raise ValueError("Required tool grammars need a tool parser.")
    if not reasoning_parser or not ReasoningParserFactory.resolves_thinking_from_prompt(
            reasoning_parser):
        raise ValueError(
            "Required tool grammars need a reasoning parser that resolves its "
            "mode from the rendered prompt. Configure the server with "
            "--reasoning_parser nemotron-v3 (or a compatible parser alias).")
    if not request.tools and not has_dynamic_tools:
        raise ValueError("tool_choice='required' requires tools.")
    if not request.add_generation_prompt:
        raise ValueError(
            "Required tool grammars need add_generation_prompt=True.")
    if request.prompt_token_ids is not None or request.prompt_token_ids_b64:
        handoff = request.disaggregated_params
        if (handoff is None or handoff.request_type != "generation_only"
                or handoff.resolved_thinking is None):
            raise ValueError(
                "Required tool grammars with prompt token IDs need the context "
                "worker's resolved thinking mode on a generation-only request.")
    if sampling_params.guided_decoding is not None:
        raise ValueError(
            "tool_choice='required' cannot be combined with response_format "
            "or other guided-decoding settings.")


def _configure_parser_special_token_decoding(
        sampling_params: SamplingParams, reasoning_parser_name: Optional[str],
        tool_parser_name: Optional[str], has_tools: bool) -> None:
    """Configure detokenization for parsers that consume special tokens."""
    needs_compact_special_tokens = False
    if reasoning_parser_name and ReasoningParserFactory.needs_raw_special_tokens(
            reasoning_parser_name):
        # Unlike the tool-parser flag below, this applies to every chat
        # request: reasoning delimiters are special tokens regardless of
        # whether tools are attached.
        sampling_params.skip_special_tokens = False
        needs_compact_special_tokens = ReasoningParserFactory.compacts_special_tokens(
            reasoning_parser_name)

    if tool_parser_name and has_tools:
        tool_parser_cls = ToolParserFactory.parsers.get(
            tool_parser_name.lower())
        if tool_parser_cls and getattr(tool_parser_cls,
                                       'needs_raw_special_tokens', False):
            sampling_params.skip_special_tokens = False
            needs_compact_special_tokens |= tool_parser_name.lower(
            ) == "kimi_k3"

    if needs_compact_special_tokens:
        # K3 XTML places ordinary-text tag names directly between special
        # tokens, for example ``<|open|>tools<|sep|>``. Inserting spaces here
        # changes the protocol and prevents the K3 parsers from matching it.
        sampling_params.spaces_between_special_tokens = False


def _snapshot_embeds_prompt(prompt: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a prompt_embeds prompt and take the engine's owned snapshot.

    Blocking (copy, finiteness check, hash); run it off the event loop.
    ``generate_async`` takes the snapshot as is, and nothing here keeps it.
    """
    token_ids, snapshot = prebuild_prompt_embeds(
        prompt.get("prompt_token_ids"), prompt["prompt_embeds"],
        prompt.get("prompt_embeds_mask"))
    return {"prompt_token_ids": token_ids, "prompt_embeds": snapshot}


def _prepare_completion_embeds(
        payloads: List[str], max_bytes: int,
        hidden_size: Optional[int]) -> List[Dict[str, Any]]:
    """Decode completion prompt_embeds payloads into engine prompts; blocking."""
    tensors = decode_prompt_embeds(payloads,
                                   max_bytes=max_bytes,
                                   hidden_size=hidden_size)
    return [_snapshot_embeds_prompt({"prompt_embeds": t}) for t in tensors]


def _prepare_chat_embeds(text: str, parts: List[ChatPromptEmbedsPart],
                         payload_rows: List[torch.Tensor], res: RenderResources,
                         add_special_tokens: bool) -> Dict[str, Any]:
    """Place chat prompt_embeds parts and snapshot the prompt; blocking."""
    return _snapshot_embeds_prompt(
        splice_chat_prompt_embeds(text,
                                  parts,
                                  payload_rows,
                                  resource_tokenizer(res),
                                  add_special_tokens,
                                  continuation=resource_continuation(res)))


def _single_tool_call_stops(tool_parser_name: Optional[str]) -> tuple[str, ...]:
    """The texts that end one tool call in this format; empty if it has none.

    See ``BaseToolParser.single_call_stops``.
    """
    if not tool_parser_name:
        return ()
    tool_parser_cls = ToolParserFactory.parsers.get(tool_parser_name.lower())
    if tool_parser_cls is None:
        return ()
    return tool_parser_cls().single_call_stops


def _stop_after_first_tool_call(sampling_params: SamplingParams,
                                stops: tuple[str, ...]) -> bool:
    """End generation on the first of ``stops`` and keep it in the output.

    This honours a request for at most one tool call per turn without
    rewriting what the model wrote: ``stops`` end one call
    (``BaseToolParser.single_call_stops``), and the tool parser needs the
    matched text to read that call as complete. ``include_stop_str_in_output``
    covers every stop of a request, so nothing changes when the request's
    own stop strings or ids are to be left out of the output.

    Returns:
        Whether the stops were added.
    """
    client_stops = sampling_params.stop
    if isinstance(client_stops, str):
        client_stops = [client_stops]
    client_stops = list(client_stops or [])
    if ((client_stops or sampling_params.stop_token_ids)
            and not sampling_params.include_stop_str_in_output):
        return False
    sampling_params.stop = client_stops + [
        stop for stop in stops if stop not in client_stops
    ]
    sampling_params.include_stop_str_in_output = True
    return True


def _record_generator_termination(generator) -> None:
    """Classify a fatal generator error without exposing exception details."""
    component = "llm"
    reporting_source = "self"
    termination_kind = "exception"
    try:
        from tensorrt_llm.llmapi.engine_client.proxy import \
            GenerationExecutorProxy

        if isinstance(getattr(generator, "_executor", None),
                      GenerationExecutorProxy):
            component = "engine_worker"
            reporting_source = "executor_proxy"
            termination_kind = "worker_failure"
    except Exception:
        pass
    record_termination_observation(
        TerminalOutcome(
            termination_kind=termination_kind,
            component=component,
            reporting_source=reporting_source,
            exit_code_known=False
            if termination_kind == "worker_failure" else None,
        ))


def _build_tool_strict_guided_decoding_params(
    tools: Optional[List[ChatCompletionToolsParam]],
    tool_parser_name: Optional[str],
    *,
    guided_decoding_backend: Optional[str] = None,
) -> Optional[GuidedDecodingParams]:
    """Build GuidedDecodingParams with structural tags for strict tool calls.

    When a tool has ``strict=True`` in its function definition, the server uses
    constrained decoding to guarantee that the generated tool call arguments
    match the function's ``parameters`` JSON Schema.

    Custom parsers whose ``applies_strict_tool_default()`` returns True may
    supply a server-side strict default for omitted ``strict`` fields when
    ``guided_decoding_backend == "xgrammar"``. Otherwise returns None if no tool
    has ``strict=True`` or the parser doesn't support structural tags.
    """
    if not tools or not tool_parser_name:
        return None

    has_strict = any(tool.function.strict for tool in tools)
    tool_parser_cls = ToolParserFactory.parsers.get(tool_parser_name.lower())
    if tool_parser_cls is None:
        if has_strict:
            logger.warning(
                "Tool parser '%s' not found, cannot enforce strict mode for tools.",
                tool_parser_name)
        return None

    uses_server_default = (not has_strict
                           and tool_parser_cls.applies_strict_tool_default())
    if not has_strict and not uses_server_default:
        return None
    if uses_server_default and guided_decoding_backend != "xgrammar":
        logger.warning_once(
            f"Tool parser '{tool_parser_name}' strict-tool default requires "
            f"guided_decoding_backend='xgrammar' (got {guided_decoding_backend!r}); "
            "skipping server-default tool grammar.",
            key=("strict_tool_default_non_xgrammar", tool_parser_name,
                 guided_decoding_backend),
        )
        return None

    parser = tool_parser_cls()
    # Parsers whose wire format can't be expressed through structure_info
    # triples (kimi_k3 XTML) provide a complete format themselves.
    custom_format = parser.build_strict_structural_tag_format(
        tools, allow_strict_default=(guided_decoding_backend == "xgrammar"))
    if custom_format is not None:
        resp_format = ResponseFormat(type="structural_tag",
                                     format=custom_format)
        return GuidedDecodingParams(structural_tag=resp_format.model_dump_json(
            by_alias=True, exclude_none=True))
    if not has_strict:
        return None
    if not parser.supports_structural_tag():
        logger.warning(
            "Tool parser '%s' does not support structural tags, "
            "cannot enforce strict mode for tools.", tool_parser_name)
        return None

    get_info = parser.structure_info()

    tags = []
    triggers = set()
    for tool in tools:
        info = get_info(tool.function.name)
        triggers.add(info.trigger)

        if tool.function.strict and tool.function.parameters:
            # Strict tool: constrain arguments to match the JSON Schema
            content = {
                "type": "json_schema",
                "json_schema": tool.function.parameters,
            }
        else:
            # Non-strict tool or no parameters: allow any text
            content = {"type": "any_text"}

        tags.append({
            "begin": info.begin,
            "content": content,
            "end": info.end,
        })

    stag_format = {
        "type": "triggered_tags",
        "triggers": sorted(triggers),
        "tags": tags,
    }

    resp_format = ResponseFormat(type="structural_tag", format=stag_format)
    return GuidedDecodingParams(structural_tag=resp_format.model_dump_json(
        by_alias=True, exclude_none=True))


def _parser_extracts_forced_tool_calls(tool_parser_name) -> bool:
    """Whether this parser extracts forced calls from its own markup.

    Mirrors ``_forced_choice_uses_tool_parser`` in postprocess_handlers: those
    parsers emit native markup on a forced call and the post-processor parses
    it, so the request must not be constrained (or rejected) here.
    """
    if not tool_parser_name:
        return False
    parser_cls = ToolParserFactory.parsers.get(tool_parser_name.lower())
    return bool(parser_cls
                and getattr(parser_cls, "extracts_forced_tool_calls", False))


def _build_forced_tool_call_decoding(tools, tool_parser_name, forced_tool_name):
    r"""Build the begin-prefix and guided-decoding params for a named tool_choice.

    OpenAI / Azure spec: ``tool_choice={"type":"function","function":{"name":"X"}}``
    must force the model to emit exactly one tool call to function ``X``.

    Unlike the strict-tools path (which relies on xgrammar's *triggered*
    structural tags and is therefore non-mandatory by design), this path
    forces the call by:

    1. Asking the caller to prepend ``begin_prefix`` (e.g.
       ``<tool_call>\n{"name":"X", "arguments":``) to the rendered prompt
       so the model starts generation *already inside* the tool call. It is
       the parser's `forced_call_prefix` followed by its `begin`.
    2. Constraining what follows with a plain JSON-schema (or json-object)
       guided-decoding mode so the arguments are guaranteed to be valid
       against ``tool.function.parameters``.

    The caller is then responsible for synthesizing the resulting
    ``tool_calls`` entry — the raw model output is the JSON arguments
    string of the forced function call.

    Raises:
        ValueError: if ``tools`` is empty, ``tool_parser_name`` is unset, the
            parser is not registered, the parser does not support structural
            tags, or ``forced_tool_name`` is not in ``tools``.
    """
    if not tools:
        raise ValueError("tool_choice requires a named function "
                         f"'{forced_tool_name}' but no tools were provided.")
    if not tool_parser_name:
        raise ValueError(
            "tool_choice with a named function requires a tool parser "
            "to be configured on the server (use --tool_parser).")

    tool_parser_cls = ToolParserFactory.parsers.get(tool_parser_name.lower())
    if tool_parser_cls is None:
        raise ValueError(
            f"Tool parser '{tool_parser_name}' is not registered; cannot "
            f"force tool_choice to function '{forced_tool_name}'.")

    parser = tool_parser_cls()
    if not parser.supports_structural_tag():
        raise ValueError(
            f"Tool parser '{tool_parser_name}' does not support structural "
            "tags, which are required to honor tool_choice with a named "
            "function.")

    forced_tool = next(
        (t for t in tools if t.function.name == forced_tool_name), None)
    if forced_tool is None:
        available = sorted(t.function.name for t in tools if t.function.name)
        raise ValueError(
            f"tool_choice requested function '{forced_tool_name}' which is "
            f"not present in `tools`. Available functions: {available}.")

    info = parser.structure_info()(forced_tool.function.name)
    begin_prefix = parser.forced_call_prefix(
        forced_tool.function.name) + info.begin

    if forced_tool.function.parameters:
        guided = GuidedDecodingParams(json=forced_tool.function.parameters)
    else:
        # No parameters declared — still require a JSON object (typically ``{}``)
        # so the synthesized ``arguments`` field is well-formed JSON.
        guided = GuidedDecodingParams(json_object=True)

    return begin_prefix, guided


_MAX_PROFILE_OUTPUT_DIR_LEN = 4096
_MAX_PROFILE_PATH_COMPONENT_BYTES = 255
_MAX_PROFILE_SYMLINK_HOPS = 40
_MAX_PROFILE_PATH_STEPS = 4096
_PROFILE_OUTSIDE_ROOT_ERROR = (
    "output_dir must stay within TLLM_TORCH_PROFILER_DIR "
    "when request signing is disabled")


def _resolve_dir_path(path: str,
                      *,
                      base: Optional[str] = None,
                      confinement_root: Optional[str] = None) -> str:
    """Resolve ``path`` in a single O(N) forward pass, rejecting loops, dangling links, and non-dirs."""
    if "\x00" in path:
        raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR)
    if os.path.isabs(path):
        cur = os.sep
    elif base is not None:
        cur = base
    else:
        try:
            cur = os.path.realpath(os.getcwd(), strict=True)
        except OSError as exc:
            raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR) from exc

    queue: deque[str] = deque(path.split(os.sep))
    seen_links = 0
    steps = 0
    missing = False

    while queue:
        steps += 1
        if steps > _MAX_PROFILE_PATH_STEPS:
            raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR)
        part = queue.popleft()
        if not part or part == ".":
            continue
        if len(os.fsencode(part)) > _MAX_PROFILE_PATH_COMPONENT_BYTES:
            raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR)
        if part == "..":
            if missing:
                raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR)
            if confinement_root is not None and cur == confinement_root:
                raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR)
            cur = os.path.dirname(cur)
            continue

        nxt = os.path.join(cur, part)
        if missing:
            cur = nxt
            continue

        try:
            st = os.lstat(nxt)
        except FileNotFoundError:
            missing = True
            cur = nxt
            continue
        except OSError as exc:
            raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR) from exc

        if stat_module.S_ISLNK(st.st_mode):
            seen_links += 1
            if seen_links > _MAX_PROFILE_SYMLINK_HOPS:
                raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR)
            try:
                target_st = os.stat(nxt)
                if not stat_module.S_ISDIR(target_st.st_mode):
                    raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR)
                link_target = os.readlink(nxt)
            except OSError as exc:
                raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR) from exc
            if os.path.isabs(link_target):
                cur = os.sep
            for link_part in reversed(link_target.split(os.sep)):
                if link_part:
                    queue.appendleft(link_part)
        elif not stat_module.S_ISDIR(st.st_mode):
            raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR)
        else:
            cur = nxt

    return cur


def _resolve_unsigned_profile_output_dir(output_dir: str) -> str:
    root_env = envs.TLLM_TORCH_PROFILER_DIR
    if not root_env:
        raise ValueError("output_dir needs runtime-control request signing "
                         "or TLLM_TORCH_PROFILER_DIR")
    if len(output_dir) > _MAX_PROFILE_OUTPUT_DIR_LEN:
        raise ValueError(
            f"output_dir must be at most {_MAX_PROFILE_OUTPUT_DIR_LEN} characters"
        )

    resolved_root = _resolve_dir_path(root_env)
    if os.path.isabs(output_dir):
        out_parts = [p for p in output_dir.split(os.sep) if p and p != "."]
        rel_parts: Optional[List[str]] = None
        raw_abs = (root_env if os.path.isabs(root_env) else os.path.join(
            os.getcwd(), root_env))
        for prefix in (raw_abs, resolved_root):
            pre_parts = [p for p in prefix.split(os.sep) if p and p != "."]
            if out_parts[:len(pre_parts)] == pre_parts:
                rel_parts = out_parts[len(pre_parts):]
                break
        if rel_parts is None:
            raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR)
        resolved = _resolve_dir_path(os.sep.join(rel_parts),
                                     base=resolved_root,
                                     confinement_root=resolved_root)
    else:
        resolved = _resolve_dir_path(output_dir,
                                     base=resolved_root,
                                     confinement_root=resolved_root)

    if os.path.commonpath([resolved_root, resolved]) != resolved_root:
        raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR)
    rel = os.path.relpath(resolved, resolved_root)
    forwarded = root_env if rel == "." else os.path.join(root_env, rel)
    if (len(os.fsencode(resolved)) >= _MAX_PROFILE_OUTPUT_DIR_LEN
            or len(os.fsencode(forwarded)) >= _MAX_PROFILE_OUTPUT_DIR_LEN):
        raise ValueError(_PROFILE_OUTSIDE_ROOT_ERROR)
    return forwarded


def _new_media_dir(root: Path) -> Path:
    """Create a directory under ``root`` stamped with the current time.

    ``mkdir`` without ``exist_ok`` is what makes this safe: the kernel either
    creates the directory or raises, so two servers starting in the same
    second take separate names instead of sharing one.
    """
    stamp = datetime.now().strftime("%y%m%d-%H%M%S")
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        candidate = root / (stamp if n == 1 else f"{stamp}-{n}")
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            n += 1


def _resolve_media_dir() -> Path:
    """Create and return the directory to store generated media in.

    ``TRTLLM_MEDIA_STORAGE_PATH`` names the directory outright, empty meaning
    unset. Otherwise it goes beside the working directory, and where that
    cannot be written it goes to a private temporary one: a shared ``/tmp``
    holds directories owned by other users, so the fallback takes a name
    nobody else can hold rather than a fixed one.
    """
    explicit = envs.TRTLLM_MEDIA_STORAGE_PATH
    if explicit:
        path = Path(explicit)
        path.mkdir(parents=True, exist_ok=True)
        return path
    try:
        return _new_media_dir(Path.cwd() / "trtllm_generated")
    except OSError:
        # OSError rather than PermissionError: a read-only mount raises
        # EROFS, which is not one.
        stamp = datetime.now().strftime("%y%m%d-%H%M%S")
        return Path(tempfile.mkdtemp(prefix=f"trtllm_generated-{stamp}-"))


def _normalize_image_output(image) -> list:
    """Normalize image output to a list of individual images.

    Handles single tensors, batched 4D tensors, and lists.
    """
    if isinstance(image, list):
        return image
    if hasattr(image, "dim") and image.dim() == 4:
        return [image[i] for i in range(image.shape[0])]
    return [image]


def _image_output_size(image) -> Optional[str]:
    pil_size = getattr(image, "size", None)
    if isinstance(pil_size, tuple) and len(pil_size) >= 2:
        width, height = pil_size[:2]
        return f"{int(width)}x{int(height)}"

    shape = getattr(image, "shape", None)
    if shape is None:
        return None

    dims = tuple(int(dim) for dim in shape)
    if len(dims) == 2:
        height, width = dims
    elif len(dims) == 3:
        if dims[0] in (1, 3, 4) and dims[1] > 4 and dims[2] > 4:
            height, width = dims[1], dims[2]
        else:
            height, width = dims[0], dims[1]
    else:
        return None

    return f"{width}x{height}"


def resolve_spec_decode_num_spec_tokens(args: Any) -> Optional[int]:
    """Fixed per-step draft bound to report, or None when there is not one.

    Emitted as ``num_spec_tokens`` and used to size the acceptance histogram, so
    a wrong answer here makes every histogram the wrong width. Returns None both
    when speculative decoding is off and when ``draft_len_schedule`` is set --
    the bound genuinely varies by batch size there, and None is the honest
    answer rather than reporting whichever value happened to be configured.
    """
    spec_config = getattr(args, "speculative_config", None) if args else None
    if spec_config is None or getattr(spec_config, "draft_len_schedule", None):
        return None
    return getattr(spec_config, "max_draft_len", None)


_InputProcessingResult = TypeVar("_InputProcessingResult")


class OpenAIServer(_VideoRoutesMixin):

    @staticmethod
    def _iteration_stats_buffer_maxlen(
            iter_stats_max_iterations: Optional[int]) -> Optional[int]:
        if iter_stats_max_iterations is None or iter_stats_max_iterations == 0:
            return 1000
        if iter_stats_max_iterations < 0:
            return None
        return iter_stats_max_iterations

    def __init__(
            self,
            generator: Union[LLM, MultimodalEncoder, "VisualGen"],
            model: str,
            tool_parser: Optional[str],
            server_role: Optional[ServerRole],
            metadata_server_cfg: MetadataServerConfig,
            disagg_cluster_config: Optional[DisaggClusterConfig] = None,
            multimodal_server_config: Optional[MultimodalServerConfig] = None,
            chat_template: Optional[str] = None,
            allow_request_chat_template: bool = False,
            embedding_max_queue_delay: float = 0.005,
            embedding_max_queue_size: int = 2048,
            input_processor_workers: int = 8,
            media_load_workers: int = 8,
            internal_disagg_auth_key: Optional[str] = None,
            enable_rl_control_endpoints: bool = False,
            rl_control_api_key: Optional[str] = None,
            enable_runtime_control_endpoints: bool = False,
            runtime_control_api_key: Optional[str] = None,
            multi_frontend_serving: Optional[MultiFrontendServing] = None,
            graceful_shutdown_timeout: Optional[int] = None,
            enable_checkpoint_mode: bool = False,
            enable_prompt_embeds: bool = False) -> None:
        if graceful_shutdown_timeout is not None and graceful_shutdown_timeout <= 0:
            raise ValueError(
                "graceful_shutdown_timeout must be a positive number of "
                f"seconds, got {graceful_shutdown_timeout}")
        # Seconds uvicorn waits after a shutdown signal for request handlers
        # still running before it cancels them; None waits for every handler.
        self.graceful_shutdown_timeout = graceful_shutdown_timeout
        from tensorrt_llm.executor.checkpoint import checkpoint_enabled
        if isinstance(generator, LLM) and checkpoint_enabled(
                generator.args.env_overrides) != enable_checkpoint_mode:
            raise ValueError(
                "Native and HTTP checkpoint opt-in must match; use "
                "--enable_checkpoint_mode for serving.")
        if enable_checkpoint_mode and (not runtime_control_api_key
                                       or not isinstance(generator, LLM) or
                                       generator.args.num_serve_frontends != 1
                                       or server_role is not None):
            raise ValueError(
                "Checkpoint mode requires an authenticated, single-frontend "
                "aggregated LLM server.")
        if enable_rl_control_endpoints:
            logger.warning(
                "RL control endpoints are deprecated; use generic runtime "
                "control endpoints for memory checkpointing.")
        if enable_rl_control_endpoints and enable_runtime_control_endpoints:
            raise ValueError(
                "Legacy RL control and runtime control endpoints cannot both "
                "be enabled.")
        if enable_rl_control_endpoints and not rl_control_api_key:
            raise ValueError(
                "rl_control_api_key is required when RL control endpoints are enabled"
            )
        if enable_rl_control_endpoints and not isinstance(generator, AsyncLLM):
            raise ValueError("RL control endpoints require AsyncLLM")
        if (enable_runtime_control_endpoints
                and server_role is ServerRole.EMBEDDING):
            raise ValueError(
                "Runtime control endpoints are not supported for embedding servers"
            )
        if enable_runtime_control_endpoints and not runtime_control_api_key:
            raise ValueError(
                "runtime_control_api_key is required when runtime control "
                "endpoints are enabled")
        if enable_runtime_control_endpoints and not isinstance(generator, LLM):
            raise ValueError("Runtime control endpoints require LLM")
        if (enable_runtime_control_endpoints
                and generator.args.sleep_config is None):
            raise ValueError("Runtime control endpoints require sleep_config")
        if (enable_runtime_control_endpoints
                and generator.args.num_serve_frontends > 1):
            raise ValueError(
                "Runtime control endpoints require num_serve_frontends=1 "
                "because replay protection is local to each frontend.")

        # A broken built-in extension module must fail the server start, not
        # the first request that consults it.
        load_builtin_extensions()
        self.generator = generator
        self._is_visual_gen = _is_visual_gen_instance(generator)
        # Keep the established embedding_* constructor keywords for API
        # compatibility; the underlying batcher is shared by encode-only roles.
        self._encode_max_queue_delay = embedding_max_queue_delay
        self._encode_max_queue_size = embedding_max_queue_size
        self.encode_batcher: Optional[EncodeBatcher] = None
        self.tool_parser = tool_parser
        # Attached frontends serve the launcher's port: only it registers.
        self._registers_server = (multi_frontend_serving is None
                                  or multi_frontend_serving.is_launcher)
        self.metadata_server = (create_metadata_server(metadata_server_cfg)
                                if self._registers_server else None)
        self.disagg_cluster_config = disagg_cluster_config
        self.multimodal_server_config = multimodal_server_config
        # Seed media-IO decode defaults from the model's input processor, then
        # let the server's --media_io_kwargs win (per-request kwargs still
        # override at request time).
        ip = getattr(self.generator, "input_processor", None)
        if isinstance(ip, BaseMultimodalInputProcessor):
            model_pref = ip.get_preferred_media_io_kwargs() or {}
            _validate_media_io_kwargs(model_pref)
            if model_pref:
                cfg = self.multimodal_server_config or MultimodalServerConfig()
                merged = {m: dict(kw) for m, kw in model_pref.items()}
                for modality, kw in (cfg.media_io_kwargs or {}).items():
                    merged.setdefault(modality, {}).update(kw)
                cfg.media_io_kwargs = merged
                self.multimodal_server_config = cfg
        if self._is_visual_gen:
            check_path_response_policy()

        self.allow_request_chat_template = allow_request_chat_template
        # Clients may send tensor payloads (prompt_embeds) only when enabled.
        self.enable_prompt_embeds = enable_prompt_embeds
        # Read at startup so a bad TRTLLM_PROMPT_EMBEDS_MAX_BYTES fails here.
        self._prompt_embeds_max_bytes = (prompt_embeds_max_bytes()
                                         if enable_prompt_embeds else None)
        self._internal_disagg_auth_key = internal_disagg_auth_key
        self._enable_rl_control_endpoints = enable_rl_control_endpoints
        self._rl_control_api_key = rl_control_api_key
        self._enable_runtime_control_endpoints = enable_runtime_control_endpoints
        self._runtime_control_api_key = runtime_control_api_key
        self._runtime_control_replay_cache = RuntimeControlReplayCache()
        # Guards fatal-error SIGINT delivery so concurrent /health probes and
        # engine/launcher-loss callbacks cannot stack a second SIGINT on uvicorn.
        self._shutdown_signal_lock = threading.Lock()
        self._shutdown_signaled = False
        # The gather in flight for GET /memory_report, shared by concurrent requests.
        self._memory_report_task: Optional[asyncio.Future] = None
        self.server_role = server_role
        # Will be set in __call__
        self.binding_addr = None
        self.host = None
        self.port = None

        # Dedicated thread pools keep input and multimodal preprocessing off
        # the asyncio default executor and let the stages be sized independently.
        self._input_proc_executor = ThreadPoolExecutor(
            max_workers=input_processor_workers,
            thread_name_prefix="trtllm_inputproc",
        )
        self._media_load_executor = ThreadPoolExecutor(
            max_workers=media_load_workers,
            thread_name_prefix="trtllm_media_load",
        )
        BaseMediaIO.set_executor(self._media_load_executor)
        log_allowed_local_media_path()
        # /metrics reads iteration stats with a blocking call that waits up to
        # 2 s. A dedicated thread keeps those waits off the default executor,
        # which request handling also uses; get_iteration_stats runs at most
        # one read on it at a time.
        self._metrics_stats_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="trtllm_metrics_stats",
        )
        self._metrics_stats_read: Optional[asyncio.Future] = None
        # Whether a scrape is awaiting the last read, and whether a scrape has
        # returned its stats.
        self._metrics_stats_read_waiting = False
        self._metrics_stats_read_consumed = True

        model_dir = Path(model)
        if model_dir.exists() and model_dir.is_dir():
            self.model = model_dir.name
        else:
            self.model = model
        self.metrics_collector = None
        args = getattr(self.generator, "args", None)
        perf_metrics_output_dir = (getattr(args, "perf_metrics_output_dir",
                                           None) if args else None)
        perf_metrics = resolve_perf_metrics_config(
            getattr(args, "return_perf_metrics", False),
            perf_metrics_output_dir)
        self._expose_perf_metrics = perf_metrics.expose_response_metrics
        self._collect_perf_metrics = perf_metrics.collect_request_metrics
        # Per-request spec-decode acceptance stats. Deliberately independent of
        # return_perf_metrics: coupling them would mean asking for acceptance
        # numbers silently mounts the Prometheus endpoint too.
        self._per_request_spec_decode_stats = bool(
            args and getattr(args, "per_request_spec_decode_stats", False))
        self._spec_decode_num_spec_tokens = resolve_spec_decode_num_spec_tokens(
            args)
        # AsyncLLM uses this flag to request engine-level snapshots. Preserve the
        # original value separately because only it controls public headers.
        if self._collect_perf_metrics and args is not None:
            args.return_perf_metrics = True
        server_kind = server_role.name.lower(
        ) if server_role is not None else "server"
        self._perf_metrics_writer = PerfMetricsJsonlWriter(
            perf_metrics_output_dir, server_kind)
        # Multi-frontend serving: see serve/multi_frontend.py.
        self._multi_frontend = multi_frontend_serving
        self._frontend_affinity_ready = (multi_frontend_serving is None or
                                         not multi_frontend_serving.is_launcher)
        self._frontend_affinity_ready_path: Optional[Path] = None
        if (multi_frontend_serving is not None
                and multi_frontend_serving.num_frontends > 1
                and self.generator.args.serve_frontend_affinity_port_stride
                is not None):
            self._frontend_affinity_ready_path = Path(
                multi_frontend_serving.launcher_uds).with_name(
                    "frontend_affinity_ready")
        self._launcher_forwarder: Optional[LauncherForwarder] = None
        self._launcher_watchdog: Optional[AttachedFrontendWatchdog] = None
        self._launcher_watchdog_task: Optional[asyncio.Task] = None
        if multi_frontend_serving is not None and multi_frontend_serving.is_attached:
            launcher_pid = multi_frontend_serving.launcher_pid
            if launcher_pid is None:
                raise ValueError(
                    "launcher_pid is required for an attached frontend")
            self._launcher_forwarder = LauncherForwarder(
                multi_frontend_serving.launcher_uds)
            self._launcher_watchdog = AttachedFrontendWatchdog(
                self._launcher_forwarder, launcher_pid, self._on_launcher_lost)
        self._tokenization_owners: Optional[
            TokenizationOwners] = start_tokenization_owners(
                multi_frontend_serving,
                getattr(generator, "input_processor", None))
        self._shared_clock_offset: Optional[SharedClockOffset] = (
            SharedClockOffset(
                os.path.dirname(multi_frontend_serving.launcher_uds))
            if multi_frontend_serving is not None else None)
        self._clock_offset_task: Optional[asyncio.Task] = None
        # Idle observations and failed transfers can arrive without a successful request.
        self._iteration_stats_poll_interval = 1.0
        self._iteration_stats_collector_task = None
        self._iteration_stats_wakeup_event = asyncio.Event()
        # Bounded snapshot of iteration stats for the GET /metrics handler.
        # When the background Prometheus collector loop is active, it is the
        # sole consumer of the engine's stats queue and appends each drained
        # stat here; /metrics then serves from this buffer instead of racing
        # the loop for the queue. Created lazily when the loop starts.
        # See nvbug 6102381.
        self._iteration_stats_buffer: Optional[deque] = None
        # Rank-adjusted clock mapped to the disaggregated server's clock domain.
        self._adjusted_steady_clock = AdjustedSteadyClock()

        # Energy monitoring
        self.energy_monitor = None

        # as disagg-worker
        self.disagg_cluster_storage = None
        self.disagg_cluster_worker = None
        self._registration_task: Optional[asyncio.Task] = None
        self.resource_governor = None

        # Skip loading AutoProcessor and model_config for VISUAL_GEN models
        # These are LLM-specific and can cause unnecessary memory usage
        if self._is_visual_gen:
            self._init_visual_gen()
        else:
            self._init_llm(chat_template)
        self._postproc = select_postproc_strategy(self.postproc_worker_enabled)

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            await self._perf_metrics_writer.start()
            self._register_server()

            # VisualGen has no args
            if not self._is_visual_gen:
                # Start energy monitoring if enabled
                if getattr(self.generator.args, "enable_energy_metrics", False):
                    try:
                        world_size = self.generator.args.parallel_config.world_size
                        self.energy_monitor = EnergyMonitor(world_size)
                        logger.info("Initialized GPU energy monitoring")
                    except Exception as e:
                        logger.warning(
                            f"Failed to initialize GPU energy monitoring: {e}")
                        self.energy_monitor = None

                # Start background iteration stats collector if metrics are enabled
                # The PyTorch backend args include `enable_iter_perf_stats`.
                # Attached frontends leave the engine queue to the launcher.
                if self._launcher_watchdog is not None:
                    self._launcher_watchdog_task = asyncio.create_task(
                        self._launcher_watchdog.run())
                    self._clock_offset_task = asyncio.create_task(
                        follow_clock_offset(self._shared_clock_offset,
                                            self._apply_shared_clock_offset))
                    logger.info(
                        "Attached frontend: forwarding launcher-owned routes "
                        f"to {self._multi_frontend.launcher_uds}")
                elif self.metrics_collector and getattr(
                        self.generator.args, "enable_iter_perf_stats", True):
                    # The background loop becomes the sole consumer of the
                    # engine stats queue; /metrics reads from a tee buffer
                    # bounded by iter_stats_max_iterations to avoid racing
                    # the loop for the queue (nvbug 6102381).
                    # One shared buffer is sufficient while this collector task
                    # is the only consumer of the engine iteration-stats queue.
                    # Other consumers can read it through get_iteration_stats(),
                    # which clears the buffer. Adding another queue consumer
                    # requires revisiting the buffering and clearing ownership.
                    max_buf = self._iteration_stats_buffer_maxlen(
                        getattr(self.generator.args,
                                "iter_stats_max_iterations", 1000))
                    self._iteration_stats_buffer = deque(maxlen=max_buf)
                    self._iteration_stats_collector_task = asyncio.create_task(
                        self._iteration_stats_collector_loop())
                    # Wake up the collector immediately so it processes the
                    # initial stats emitted by the executor at startup (e.g.
                    # cache_config_info).
                    self._iteration_stats_wakeup_event.set()
                    logger.info(
                        "Started background iteration stats collector task")

            # The encode batcher must start inside the running event loop,
            # hence here rather than __init__.
            if self.encode_batcher is not None:
                await self.encode_batcher.start()
                logger.info("Started encode dynamic batcher")

            yield

            if self._registration_task is not None:
                self._registration_task.cancel()
                await asyncio.gather(self._registration_task,
                                     return_exceptions=True)
            await self._perf_metrics_writer.close()
            for task in (self._launcher_watchdog_task, self._clock_offset_task):
                if task is not None:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            if self._launcher_forwarder is not None:
                await self._launcher_forwarder.close()
            if self._tokenization_owners is not None:
                await asyncio.to_thread(self._tokenization_owners.close)
            if self.encode_batcher is not None:
                await self.encode_batcher.shutdown()
                logger.info("Stopped encode dynamic batcher")

            # Stop background iteration stats collector
            if self._iteration_stats_collector_task is not None:
                self._iteration_stats_collector_task.cancel()
                try:
                    await self._iteration_stats_collector_task
                except asyncio.CancelledError:
                    pass
                logger.info("Stopped background iteration stats collector task")

            await self._deregister_server()
            if self.resource_governor is not None:
                self.resource_governor.close()
            if self._is_visual_gen:
                await self._shutdown_image_edit_tasks()
            self.generator.shutdown()
            # A stats read still in flight fails fast now that the executor is
            # down; the /metrics handler already treats that as no stats.
            self._metrics_stats_executor.shutdown(wait=False,
                                                  cancel_futures=True)
            BaseMediaIO.clear_executor(self._media_load_executor)
            self._media_load_executor.shutdown(wait=False, cancel_futures=True)

        self.app = FastAPI(lifespan=lifespan)
        self.app.router.route_class = _MsgspecRoute
        if enable_checkpoint_mode:
            from tensorrt_llm.executor.checkpoint import CheckpointLifecycle
            from tensorrt_llm.serve.checkpoint import (
                ExecutorCheckpointBackend, register_checkpoint_routes)
            checkpoint_backend = ExecutorCheckpointBackend(generator)
            self.checkpoint_lifecycle = CheckpointLifecycle(checkpoint_backend)
            register_checkpoint_routes(
                self.app,
                self.checkpoint_lifecycle,
                self._require_runtime_control_auth,
                checkpoint_backend.ingress,
                self._check_health,
                passive_paths=frozenset({
                    "/health", "/memory_status", "/metrics", "/version",
                    "/v1/models", "/energy_metrics"
                }),
                passive_prefixes=("/prometheus/metrics", ))
        self.app.state.trust_kv_hints = envs.TRTLLM_TRUST_KV_HINTS

        @self.app.exception_handler(RequestValidationError)
        async def validation_exception_handler(request, exc):
            if request.url.path.startswith("/v1/messages"):
                # Anthropic clients expect a 400 with the Anthropic error
                # envelope, not FastAPI's 422 shape.
                if self.metrics_collector:
                    self.metrics_collector.log_request_error(http_code=400)
                return anthropic_error_response(redact_validation_error(exc),
                                                "invalid_request_error", 400)
            if self.server_role is ServerRole.VISUAL_GEN:
                return render_visual_gen_validation_error(
                    exc, self.create_error_response)
            # Non-visual-gen roles keep the shared 400 + ``{"error": ...}``
            # response shape that integration tests (e.g.
            # ``test_malformed_json_request``) and existing clients
            # expect.
            if self.metrics_collector:
                self.metrics_collector.log_request_error(http_code=400)
            # pydantic echoes each failing input verbatim, which can be
            # megabytes of base64; the error locations are what matters.
            detail = redact_validation_error(exc)
            if len(detail) > 4096:
                detail = detail[:4096] + " ... [truncated %d bytes]" % (
                    len(detail) - 4096)
            return JSONResponse(status_code=400, content={"error": detail})

        @self.app.exception_handler(NotImplementedError)
        async def not_implemented_exception_handler(
                request: Request, exc: NotImplementedError) -> Response:
            del request
            return self._create_not_supported_error(str(exc))

        # Every role serves the system endpoints. The composition root owns
        # the health probe's executor inspection and shutdown side effects.
        self.app.state.ops_serving_system = SystemServing(
            model=self.model,
            health_probe=self._health_probe,
            readiness_probe=self._frontend_is_ready)
        attach_routers(self.app, ServerCapabilities.for_role(self.server_role))

        if self.server_role is ServerRole.VISUAL_GEN:
            assert self._is_visual_gen, \
                "generator must be a VisualGen for VISUAL_GEN server"
            self.register_visual_gen_routes()
        elif self.server_role is ServerRole.MM_ENCODER:
            assert isinstance(
                self.generator, MultimodalEncoder
            ), "generator must be a MultimodalEncoder for multimodal encoder"
            self.register_mm_encoder_routes()
        elif self.server_role in (ServerRole.EMBEDDING, ServerRole.RERANK):
            assert getattr(self.generator.args, "encode_only", False), (
                "generator must be an encode_only=True LLM for an embedding "
                "or rerank server")
            self._init_encode_batcher()
            if self.server_role is ServerRole.EMBEDDING:
                self.register_embedding_routes()
                mount_decision_endpoints(self.app, self)
            else:
                self.register_rerank_routes()
        else:
            self._register_launcher_forwarding_routes()
            self.register_routes()
            if self.server_role is None:
                mount_decision_endpoints(self.app, self)

        if self._collect_perf_metrics:
            register_middlewares(self.app,
                                 collect_perf_metrics=True,
                                 expose_perf_metrics=self._expose_perf_metrics,
                                 perf_metrics_writer=self._perf_metrics_writer,
                                 adjusted_clock=self._adjusted_steady_clock,
                                 input_processing_observer=(
                                     self.metrics_collector.log_input_processing
                                     if self.metrics_collector else None))
        else:
            register_middlewares(self.app,
                                 collect_perf_metrics=False,
                                 adjusted_clock=self._adjusted_steady_clock)

    @property
    def _media_processor(self) -> Any:
        return getattr(self.generator, "input_processor", None)

    def _init_visual_gen(self):
        self.processor = None
        self.model_config = None
        self.media_storage_path = _resolve_media_dir()
        logger.info(f"VisualGen media storage path: {self.media_storage_path}")
        self.video_gen_tasks = {}
        self._image_edit_tasks: set[asyncio.Task["VisualGenOutput"]] = set()
        self._image_edit_submissions: set[
            asyncio.Task["VisualGenResult"]] = set()

    def _on_image_edit_task_done(
            self,
            task: "asyncio.Task[VisualGenOutput]",
            *,
            submission: Optional["asyncio.Task[VisualGenResult]"] = None
    ) -> None:
        """Retire an edit's generation task and observe any late failure."""
        self._image_edit_tasks.discard(task)
        if task.cancelled():
            if submission is not None:
                submission.add_done_callback(
                    self._on_image_edit_submission_done)
            return
        error = task.exception()
        if error is not None:
            logger.error(f"Background image edit generation failed: {error!r}")

    def _on_image_edit_submission_done(
            self, submission: "asyncio.Task[VisualGenResult]") -> None:
        """Observe a submission failure after its generation owner was cancelled."""
        if submission.cancelled():
            return
        error = submission.exception()
        if error is not None:
            logger.error(f"Background image edit generation failed: {error!r}")

    async def _shutdown_image_edit_tasks(self) -> None:
        """Settle submissions, then boundedly observe cancelled result waits."""
        observed = set()
        while True:
            # A cancelled await cannot stop a submitting worker. Keep its
            # executor live until the callable returns or raises, including
            # submissions registered by continuations while we were waiting.
            while self._image_edit_submissions:
                await asyncio.gather(
                    *(asyncio.shield(task)
                      for task in tuple(self._image_edit_submissions)),
                    return_exceptions=True)
            tasks = tuple(self._image_edit_tasks - observed)
            if not tasks:
                return
            observed.update(tasks)
            for task in tasks:
                task.cancel()
            _, pending = await asyncio.wait(tasks, timeout=1.0)
            if pending:
                logger.warning(
                    f"{len(pending)} image edit generation task(s) still pending at shutdown"
                )

    def _supports_image_edit(self) -> bool:
        if not self._is_visual_gen:
            return False

        executor = getattr(self.generator, "executor", None)
        if executor is None:
            return False

        pipeline = getattr(executor, "pipeline", None)
        if pipeline is not None:
            return bool(getattr(pipeline, "supports_image_edit", False))

        supports_image_edit = getattr(executor, "supports_image_edit", None)
        if supports_image_edit is not None:
            return bool(supports_image_edit)

        return False

    def _init_llm(self, chat_template: Optional[str] = None):
        self.tokenizer = self.generator.tokenizer
        hf_tokenizer_path = self.generator._hf_model_dir
        if not hf_tokenizer_path:
            hf_tokenizer_path = getattr(
                self.tokenizer.tokenizer, "name_or_path", None) or getattr(
                    self.tokenizer, "name_or_path", None)
        trust_remote_code = self.generator.args.trust_remote_code
        checkpoint_format = getattr(self.generator.args, "checkpoint_format",
                                    None)
        if checkpoint_format in (CheckpointFormat.MISTRAL,
                                 CheckpointFormat.MISTRAL_LARGE_3):
            # Do not load HF processor for mistral native checkpoints
            # even if it is available
            self.processor = None
        else:
            try:
                self.processor = AutoProcessor.from_pretrained(
                    hf_tokenizer_path, trust_remote_code=trust_remote_code)
            except Exception:
                logger.debug(
                    "Failed to load AutoProcessor or AutoConfig for %s",
                    hf_tokenizer_path)
                self.processor = None

        # load model config
        try:
            from tensorrt_llm._torch.pyexecutor.config_utils import \
                load_pretrained_config
            self.model_config = load_pretrained_config(
                hf_tokenizer_path,
                trust_remote_code=trust_remote_code,
                checkpoint_format=getattr(self.generator.args,
                                          "checkpoint_format", None))
        except Exception:
            logger.debug("Failed to load AutoConfig for %s", hf_tokenizer_path)
            self.model_config = None

        model_type = (resolve_top_level_model_type(self.model_config)
                      if self.model_config is not None else None)
        model_extension = get_serving_extension(model_type)
        self.chat_template = load_chat_template(chat_template)
        if model_extension.ignores_server_chat_template and self.chat_template:
            logger.warning("This model renders chats without a chat template; "
                           "ignoring the server chat template.")
            self.chat_template = None

        # Enable response storage for Responses API
        self.enable_store = (not envs.TRTLLM_RESPONSES_API_DISABLE_STORE
                             ) and not self.postproc_worker_enabled

        self.conversation_store = ConversationHistoryStore()

        # gpt-oss
        self.harmony_adapter: HarmonyAdapter | None = None
        disable_harmony = envs.DISABLE_HARMONY_ADAPTER
        if disable_harmony or self.model_config is None:
            self.use_harmony = False
        else:
            self.use_harmony = (type(self.model_config).model_type == "gpt_oss")

        self._ensure_post_processor_hook_supported(
            self.use_harmony,
            getattr(self.generator.args, "post_processor_hook", None))

        self.tool_call_id_type = "random"  # default tool call id type is random
        if self.model_config is not None:
            # NOTE: Use the instance-level ``model_type`` (JSON-derived) here, not
            # ``type(cfg).model_type``. ``kimi_k2`` / ``deepseek_v32`` are aliases
            # registered in ``_CONFIG_REGISTRY`` (config_utils.py) that reuse
            # ``DeepseekV3Config``, whose class-level ``model_type`` is ``"deepseek_v3"``.
            # Only the JSON ``model_type`` distinguishes these variants. Other call
            # sites that consult multimodal/chat-template registries keyed on the
            # canonical class attribute should keep using ``type(cfg).model_type``.
            if self.model_config.model_type == "kimi_k2":
                self.tool_call_id_type = "kimi_k2"
            elif self.model_config.model_type == "deepseek_v32":
                self.tool_call_id_type = "deepseek_v32"
        if model_extension.tool_call_id_type is not None:
            self.tool_call_id_type = model_extension.tool_call_id_type

        if self.generator.args.return_perf_metrics:
            set_prometheus_multiproc_dir()
            self.metrics_collector = MetricsCollector.from_args(
                self.generator.args, self.model)
            # One config-info series per server, not per frontend process.
            if self._launcher_forwarder is None:
                self.metrics_collector.log_config_from_args(
                    self.generator.args, self.model)

    @staticmethod
    def _ensure_post_processor_hook_supported(
            use_harmony: bool, post_processor_hook: Optional[str]) -> None:
        """Reject ``--post_processor_hook`` combined with a harmony/gpt-oss model.

        The harmony output path is rebuilt from raw token ids, not detokenized
        text, so the text-based hook cannot act there.
        """
        if use_harmony and post_processor_hook:
            raise ValueError(
                "--post_processor_hook is not supported with harmony/gpt-oss models "
                "in this version: the harmony output path is reconstructed from "
                "raw token ids and would bypass the text-based hook. Disable the "
                "hook or set DISABLE_HARMONY_ADAPTER=1 if the harmony path is "
                "not needed.")

    def _is_external_grpc_engine(self) -> bool:
        """Whether the generator is backed by an external trtllm.engine.v1 gRPC proxy."""
        generator = getattr(self, "generator", None)
        executor = getattr(generator, "_executor", None)
        return getattr(executor, "is_external_grpc_engine", False) is True

    @staticmethod
    def _priority_kwargs(request: object) -> Dict[str, object]:
        """The request's priority for ``generate_async``, only when the request set one."""
        model_fields = getattr(type(request), "model_fields", None)
        if model_fields is not None and "priority" not in model_fields:
            return {}
        priority = getattr(request, "priority", None)
        if priority is None:
            return {}
        return {"priority": priority}

    def _one_model_spec_dec_enabled(self) -> bool:
        """Whether requests run one-model speculative decoding, which scores only the sampled token's logprob.

        The other speculative modes keep the TorchSampler, which returns top logprobs.
        """
        spec_config = getattr(self.generator.args, "speculative_config", None)
        return (spec_config is not None
                and spec_config.spec_dec_mode.use_one_engine())

    def _logit_bias_vocab_size(self) -> int:
        for config in (self.model_config,
                       getattr(self.model_config, "text_config", None)):
            vocab_size = getattr(config, "vocab_size", None)
            if vocab_size is not None:
                return int(vocab_size)
        return int(self.tokenizer.tokenizer.vocab_size)

    def _validate_internal_disagg_request(
            self, request, raw_request: Optional[Request]) -> None:
        if (request_requires_internal_disagg_auth(request)
                and not self._has_cache_transceiver_config()):
            raise ValueError("Protected disaggregated request fields require "
                             "cache_transceiver_config to be configured")
        disaggregated_params = getattr(request, "disaggregated_params", None)
        if (disaggregated_params is not None
                and disaggregated_params.request_type.lower() in (
                    "context_only",
                    "generation_only",
                ) and not self._has_cache_transceiver_config()):
            raise ValueError("Disaggregated request types require "
                             "cache_transceiver_config to be configured")
        headers = None if raw_request is None else raw_request.headers
        require_key = self._is_external_grpc_engine() or (
            self._has_remote_disagg_transfer_backend()
            and not self._has_local_cache_transceiver_config())
        validate_internal_disagg_request(
            getattr(self, "_internal_disagg_auth_key", None),
            request,
            headers,
            require_key=require_key,
        )
        cancellation_payload = context_cancellation_submission_payload(request)
        if cancellation_payload is not None:
            if not self._has_cache_transceiver_config():
                raise ValueError(
                    "Context cancellation requires cache_transceiver_config")
            validate_context_cancellation_auth(self._internal_disagg_auth_key,
                                               "submit", cancellation_payload,
                                               headers)
            if isinstance(request, CompletionRequest) and isinstance(
                    request.prompt, list):
                if not request.prompt or isinstance(request.prompt[0],
                                                    (str, list)):
                    raise ValueError(
                        "A context cancellation reservation requires one prompt"
                    )

    async def reserve_context_cancellation(
            self, request: ContextCancellationReservationRequest,
            raw_request: Request) -> JSONResponse:
        """Reserve an identity before a cancellable context request can be admitted.

        Args:
            request: Pairing identity to reserve on the shared worker.
            raw_request: HTTP request carrying purpose-bound authentication.

        Returns:
            A worker-issued token; no model work or resources have been admitted.

        Raises:
            HTTPException: Authentication, capability, admission, or RPC failed.
        """
        try:
            validate_context_cancellation_auth(self._internal_disagg_auth_key,
                                               "reserve", request.model_dump(),
                                               raw_request.headers)
        except ValueError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        reserve = getattr(getattr(self.generator, "_executor", None),
                          "reserve_context_cancellation", None)
        if not self._accepts_context_controls() or not callable(reserve):
            raise HTTPException(status_code=409,
                                detail="Context cancellation is unsupported")
        try:
            token = await asyncio.to_thread(reserve, request.disagg_request_id,
                                            request.authorization_id,
                                            request.authorization_expires_at_ms)
        except ContextReservationCapacityError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except RPCError as error:
            if isinstance(error.cause, ContextReservationCapacityError):
                raise HTTPException(status_code=503,
                                    detail=str(error.cause)) from error
            if isinstance(error.cause, (ValueError, RuntimeError)):
                raise HTTPException(status_code=409,
                                    detail=str(error.cause)) from error
            raise HTTPException(
                status_code=503,
                detail="Context cancellation worker is unavailable") from error
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return JSONResponse(content={"token": token})

    async def cancel_context_cancellation(self,
                                          request: ContextCancellationRequest,
                                          raw_request: Request) -> JSONResponse:
        """Queue cancellation; this response is not a physical retirement receipt.

        Args:
            request: Worker-issued context admission/cancellation token.
            raw_request: HTTP request carrying purpose-bound authentication.

        Returns:
            HTTP 202 with not_submitted or queued, not a worker-handled outcome.

        Raises:
            HTTPException: Authentication failed or cancellation is unconfirmed.
        """
        try:
            validate_context_cancellation_auth(self._internal_disagg_auth_key,
                                               "cancel", request.model_dump(),
                                               raw_request.headers)
        except ValueError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        cancel = getattr(getattr(self.generator, "_executor", None),
                         "cancel_context_cancellation", None)
        if not self._accepts_context_controls() or not callable(cancel):
            raise HTTPException(status_code=409,
                                detail="Context cancellation is unsupported")
        try:
            status = await asyncio.to_thread(cancel, request.token)
        except RPCError as error:
            if isinstance(error.cause, (ValueError, RuntimeError)):
                raise HTTPException(status_code=409,
                                    detail=str(error.cause)) from error
            raise HTTPException(
                status_code=503,
                detail="Context cancellation delivery is unconfirmed"
            ) from error
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if status not in ("not_submitted", "queued"):
            raise HTTPException(
                status_code=503,
                detail="Context cancellation delivery is unconfirmed")
        return JSONResponse(content={"status": status}, status_code=202)

    def _get_scheduling_params(
            self, request: Union[ChatCompletionRequest, CompletionRequest],
            raw_request: Optional[Request]) -> SchedulingParams:
        return SchedulingParams(
            agent_hierarchy=getattr(request, "agent_hierarchy", None),
            subagent_affinity_id=validate_subagent_affinity(
                getattr(self, "_internal_disagg_auth_key", None), request,
                getattr(self, "server_role", None),
                None if raw_request is None else raw_request.headers))

    def _has_local_cache_transceiver_config(self) -> bool:
        cfg = getattr(getattr(getattr(self, "generator", None), "args", None),
                      "cache_transceiver_config", None)
        backend = (cfg.get("backend") if isinstance(cfg, dict) else getattr(
            cfg, "backend", None))
        return backend is not None

    def _has_remote_disagg_transfer_backend(self) -> bool:
        generator = getattr(self, "generator", None)
        unset = object()
        remote_backend = getattr(generator, "disagg_transfer_backend", unset)
        if remote_backend is unset:
            remote_backend = getattr(getattr(generator, "_executor", None),
                                     "disagg_transfer_backend", None)
        return isinstance(remote_backend, str) and bool(remote_backend.strip())

    def _accepts_context_controls(self) -> bool:
        """Whether this HTTP worker can accept authenticated CTX inputs."""
        return (getattr(self, "server_role", None) in (None, ServerRole.CONTEXT)
                and bool(getattr(self, "_internal_disagg_auth_key", None))
                and self._has_cache_transceiver_config())

    def _has_cache_transceiver_config(self) -> bool:
        return (self._has_local_cache_transceiver_config()
                or self._has_remote_disagg_transfer_backend())

    @staticmethod
    def _attach_multimodal_data(
            prompt: Dict[str, Any],
            request: Any,
            mm_data: Any,
            mm_item_order: Optional[List[Any]] = None) -> None:
        """Attach decoded media to the prompt dict handed to the engine.

        When the request carried no ``prompt_token_ids``, ``prompt`` is the
        chat template's output with one placeholder per media item already in
        it, so ``chat_template_applied`` tells the input processor to use it
        verbatim instead of rendering the template a second time.
        """
        prompt["multi_modal_data"] = mm_data
        if (request.prompt_token_ids is None
                and not getattr(request, "prompt_token_ids_b64", None)):
            prompt["chat_template_applied"] = True
        if mm_item_order:
            prompt["mm_item_order"] = mm_item_order

    async def await_disconnected(self, raw_request: Request, promise):
        if raw_request is None:
            return
        # A batched request is synthesised without a client socket, so
        # is_disconnected() can never become true and this poll would run at
        # 1Hz for the life of the process, holding the Request and its
        # RequestOutput -- one leaked task per batched request.
        if getattr(raw_request.state, "no_client_connection", False):
            return
        while not await raw_request.is_disconnected():
            await asyncio.sleep(1)
        if not promise.finished:
            promise.abort()
            logger.info(
                f"{raw_request.client} is disconnected, abort {promise.request_id}"
            )

    @functools.cached_property
    def _is_visual_gen(self) -> bool:
        # __init__ pre-caches this (so a probe patched during construction
        # sticks); computing on demand keeps instances built without
        # __init__ (unit tests use OpenAIServer.__new__) working.
        return _is_visual_gen_instance(self.generator)

    @property
    def postproc_worker_enabled(self) -> bool:
        if self._is_visual_gen:
            return False

        return True if self.generator.args.num_postprocess_workers > 0 else False

    @functools.cached_property
    def _postproc(self) -> PostprocStrategy:
        # __init__ pre-caches this; computing on demand keeps instances
        # built without __init__ (unit tests use OpenAIServer.__new__)
        # working.
        return select_postproc_strategy(self.postproc_worker_enabled)

    _HTTP_ERROR_TYPES: Dict[HTTPStatus, str] = {
        HTTPStatus.BAD_REQUEST: "BadRequestError",
        HTTPStatus.CONFLICT: "ConflictError",
        HTTPStatus.NOT_IMPLEMENTED: "NotImplementedError",
        HTTPStatus.SERVICE_UNAVAILABLE: "ServiceUnavailableError",
        HTTPStatus.GATEWAY_TIMEOUT: "GatewayTimeoutError",
        HTTPStatus.INTERNAL_SERVER_ERROR: "InternalServerError",
    }

    @staticmethod
    def create_error_response(
            message: str,
            err_type: str = "BadRequestError",
            status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
            error_code: Optional[Union[int, str]] = None) -> Response:
        message = sanitize_opaque_state_text(message)
        # Over-length prompts are detected from the message text because they
        # cross the executor IPC boundary as plain strings (RequestError), so
        # no exception type survives to here.
        code: Union[int, str] = (error_code if error_code is not None else
                                 status_code.value)
        if error_code is None and is_context_length_exceeded_message(message):
            code = CONTEXT_LENGTH_EXCEEDED_CODE
        error_response = ErrorResponse(message=message,
                                       type=err_type,
                                       code=code)
        return JSONResponse(content=error_response.model_dump(),
                            status_code=status_code.value)

    def _create_error_response_for_exception(
            self,
            exc: BaseException,
            *,
            default_err_type: str = "BadRequestError",
            default_status_code: HTTPStatus = HTTPStatus.BAD_REQUEST
    ) -> Response:
        """Map an exception to an OpenAI error response using duck-typed status metadata."""
        status_code = default_status_code
        err_type = default_err_type
        raw_status = getattr(exc, "http_status", None)
        if (isinstance(raw_status, int) and not isinstance(raw_status, bool)
                and 400 <= raw_status < 600):
            try:
                status_code = HTTPStatus(raw_status)
            except ValueError:
                pass
            else:
                err_type = self._HTTP_ERROR_TYPES.get(status_code,
                                                      "InternalServerError")
        elif isinstance(exc, NotImplementedError):
            status_code = HTTPStatus.NOT_IMPLEMENTED
            err_type = "NotImplementedError"
        elif isinstance(exc, RuntimeError) and self._is_external_grpc_engine():
            executor = getattr(self.generator, "_executor", None)
            is_shutdown = getattr(executor, "is_shutdown", None)
            if callable(is_shutdown) and is_shutdown():
                # BaseLLM.generate_async() checks executor.is_shutdown() before submit()
                # and raises plain RuntimeError("LLM is shutting down"); preserve 503.
                status_code = HTTPStatus.SERVICE_UNAVAILABLE
                err_type = "ServiceUnavailableError"
        error_code: Optional[Union[int, str]] = None
        if getattr(exc, "code_name", None) == "ERROR_CODE_CONTEXT_TOO_LONG":
            error_code = CONTEXT_LENGTH_EXCEEDED_CODE
        if status_code == HTTPStatus.BAD_REQUEST and error_code is None:
            return self.create_error_response(message=str(exc),
                                              err_type=err_type)
        return self.create_error_response(str(exc),
                                          err_type=err_type,
                                          status_code=status_code,
                                          error_code=error_code)

    def _create_invalid_response_id_error(self, response_id: str) -> Response:
        return self.create_error_response(
            err_type="InvalidRequestError",
            message=(f"Invalid 'response_id': '{response_id}'. "
                     "Expected an ID that begins with 'resp'."),
        )

    def _create_response_id_not_found_error(self, response_id: str) -> Response:
        return self.create_error_response(
            err_type="InvalidRequestError",
            message=f"Response with id '{response_id}' not found.",
            status_code=HTTPStatus.NOT_FOUND,
        )

    def _create_not_supported_error(self, message: str) -> Response:
        return self.create_error_response(
            err_type="NotImplementedError",
            message=message,
            status_code=HTTPStatus.NOT_IMPLEMENTED,
        )

    def _check_health(self) -> bool:
        # Encode-only requests flow through the batcher worker; if it has
        # exited the engine is up but every embedding/rerank request hangs, so
        # report unhealthy rather than a misleading 200.
        batcher = self.encode_batcher
        if batcher is not None and not batcher.is_alive():
            return False
        if self._is_visual_gen:
            # VisualGen has no check_health(), so its /health always
            # answers 200.
            return True
        return cast(Union[LLM, MultimodalEncoder],
                    self.generator).check_health()

    def register_routes(self):
        self.app.add_api_route("/health_generate",
                               self.health_generate,
                               methods=["GET"])
        self.app.add_api_route("/v1/data_transceiver_state",
                               self.data_transceiver_state,
                               methods=["GET"])
        # TODO: the metrics endpoint only reports iteration stats, not the runtime stats for now
        self.app.add_api_route("/metrics",
                               self.get_iteration_stats,
                               methods=["GET"])
        self.app.add_api_route("/energy_metrics",
                               self.get_energy_metrics,
                               methods=["GET"])
        self.app.add_api_route("/steady_clock_offset",
                               self.get_steady_clock_offset,
                               methods=["GET"])
        # Called by the disagg server to update the worker reference clock.
        self.app.add_api_route("/steady_clock_offset",
                               self.set_steady_clock_offset,
                               methods=["POST"])
        # TODO: workaround before ETCD support
        self.app.add_api_route("/kv_cache_events",
                               self.get_kv_cache_events,
                               methods=["POST"])
        self.app.add_api_route("/internal/context-cancellation/reserve",
                               self.reserve_context_cancellation,
                               methods=["POST"])
        self.app.add_api_route("/internal/context-cancellation/cancel",
                               self.cancel_context_cancellation,
                               methods=["POST"])
        resource_governor_queue = self.generator._executor.resource_governor_queue
        if resource_governor_queue is not None:
            from .resource_governor import ResourceGovernor
            self.resource_governor = ResourceGovernor(
                resource_governor_queue=resource_governor_queue,
                tokenizer=self.tokenizer,
                model_config=self.model_config,
                processor=self.processor,
                input_processor=self._media_processor,
                allow_request_chat_template=self.allow_request_chat_template,
                harmony_adapter_factory=get_harmony_adapter
                if self.use_harmony else None,
                chat_template=self.chat_template,
            )
            self.resource_governor.register_routes(self.app)
        else:
            # Resource governor is unavailable because the executor does not
            # expose a resource_governor_queue. This is expected in RPC
            # orchestrator mode (GenerationExecutorRpcProxy), non-PyExecutor
            # backends, or when enable_resource_governor is false. The
            # /_resource_governor/* endpoints will not be registered; clients
            # that attempt to call them will receive 404.
            logger.warning(
                "Resource governor is disabled: the executor backend does "
                "not provide a resource_governor_queue (e.g. RPC "
                "orchestrator mode or explicit opt-out). Endpoints under "
                "/_resource_governor/ will not be available.")
            self.resource_governor = None

        self.app.add_api_route("/v1/completions",
                               self.openai_completion,
                               methods=["POST"])
        self.app.add_api_route(
            "/v1/chat/completions",
            self.openai_chat if not self.use_harmony else self.chat_harmony,
            methods=["POST"])
        # Anthropic Messages API adapter (e.g. Claude Code as a client).
        # Not supported together with the harmony chat path (gpt-oss).
        if not self.use_harmony:
            self.app.add_api_route("/v1/messages",
                                   self.anthropic_messages,
                                   methods=["POST"])
            # Claude Code calls this before most turns to decide whether to
            # compact its context. Leaving it unregistered 404s every call,
            # which the client cannot act on.
            self.app.add_api_route("/v1/messages/count_tokens",
                                   self.anthropic_count_tokens,
                                   methods=["POST"])
            # Message Batches. Registered before /v1/messages/{...} would be,
            # so the literal paths win; FastAPI matches in registration order.
            self.app.add_api_route("/v1/messages/batches",
                                   self.anthropic_create_batch,
                                   methods=["POST"])
            self.app.add_api_route("/v1/messages/batches",
                                   self.anthropic_list_batches,
                                   methods=["GET"])
            self.app.add_api_route("/v1/messages/batches/{batch_id}",
                                   self.anthropic_get_batch,
                                   methods=["GET"])
            self.app.add_api_route("/v1/messages/batches/{batch_id}",
                                   self.anthropic_delete_batch,
                                   methods=["DELETE"])
            self.app.add_api_route("/v1/messages/batches/{batch_id}/cancel",
                                   self.anthropic_cancel_batch,
                                   methods=["POST"])
            self.app.add_api_route("/v1/messages/batches/{batch_id}/results",
                                   self.anthropic_batch_results,
                                   methods=["GET"])
        self.app.add_api_route("/v1/responses",
                               self.openai_responses,
                               methods=["POST"])
        self.app.add_api_route('/v1/responses/{response_id}',
                               self.openai_responses_get_response,
                               methods=["GET"])
        self.app.add_api_route('/v1/responses/{response_id}',
                               self.openai_responses_delete_response,
                               methods=["DELETE"])
        self.app.add_api_route("/_internal/tokenize",
                               self.tokenize,
                               methods=["POST"])

        # Profiling endpoints (PyTorch backend only)
        self._register_profile_routes()

        self._register_runtime_control_routes()
        self._register_memory_report_route()
        self._register_rl_control_routes()
        self.app.add_api_route("/server_info",
                               self._get_server_info_http,
                               name="get_server_info",
                               methods=["GET"])
        # The render and generate routes are a separate exposed surface: off
        # unless TRTLLM_ENABLE_RENDER_ENDPOINTS=1.
        mount_render_endpoints(self.app, self)
        if self.generator.args.return_perf_metrics:
            # register /prometheus/metrics
            self.mount_metrics()

    def mount_metrics(self):
        # Lazy import for prometheus multiprocessing.
        # We need to set PROMETHEUS_MULTIPROC_DIR environment variable
        # before prometheus_client is imported.
        # See https://prometheus.github.io/client_python/multiprocess/
        from prometheus_client import (CollectorRegistry, make_asgi_app,
                                       multiprocess)
        from prometheus_fastapi_instrumentator import Instrumentator
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        Instrumentator(
            should_group_status_codes=False,
            should_respect_env_var=True,
            excluded_handlers=[".*"],
            registry=registry,
        ).add().instrument(self.app).expose(self.app)
        metrics_app = make_asgi_app(registry=registry)
        metrics_route = Mount("/prometheus/metrics", metrics_app)
        metrics_route.path_regex = re.compile(
            "^/prometheus/metrics(?P<path>.*)$")
        self.app.routes.append(metrics_route)

    def register_mm_encoder_routes(self):
        # TODO: the metrics endpoint only reports iteration stats, not the runtime stats for now
        self.app.add_api_route("/metrics",
                               self.get_iteration_stats,
                               methods=["GET"])
        self.app.add_api_route("/v1/chat/completions",
                               self.openai_mm_encoder,
                               methods=["POST"])
        if self.generator.args.return_perf_metrics:
            self.mount_metrics()

    async def _require_rl_control_auth(self, raw_request: Request) -> None:
        body = await raw_request.body()
        try:
            validate_rl_control_request(self._rl_control_api_key, body,
                                        raw_request.headers)
        except ValueError as e:
            raise HTTPException(status_code=HTTPStatus.UNAUTHORIZED,
                                detail=str(e)) from e

    async def _require_runtime_control_auth(self, raw_request: Request) -> None:
        body = await raw_request.body()
        try:
            route = raw_request.scope.get("route")
            route_path = getattr(route, "path", None)
            if route_path is None:
                raise ValueError("Runtime control route is unavailable.")
            validate_runtime_control_request(
                self._runtime_control_api_key,
                raw_request.method,
                route_path,
                body,
                raw_request.headers,
                self._runtime_control_replay_cache,
            )
        except ValueError as error:
            raise HTTPException(
                status_code=HTTPStatus.UNAUTHORIZED,
                detail=str(error),
            ) from error

    def _register_profile_routes(self) -> None:
        """Register ``POST /start_profile`` and ``POST /stop_profile``.

        When a runtime-control API key is configured (via the server's
        ``runtime_control_api_key`` or ``TRTLLM_RUNTIME_CONTROL_API_KEY``),
        require runtime-control request signing on both endpoints.
        """
        api_key = (getattr(self, "_runtime_control_api_key", None)
                   or envs.TRTLLM_RUNTIME_CONTROL_API_KEY)
        dependencies = None
        if api_key:
            self._runtime_control_api_key = api_key
            if not hasattr(self, "_runtime_control_replay_cache"):
                self._runtime_control_replay_cache = RuntimeControlReplayCache()
            dependencies = [Depends(self._require_runtime_control_auth)]
        self.app.add_api_route("/start_profile",
                               self.start_profile,
                               methods=["POST"],
                               dependencies=dependencies)
        self.app.add_api_route("/stop_profile",
                               self.stop_profile,
                               methods=["POST"],
                               dependencies=dependencies)

    def _register_memory_report_route(self) -> None:
        """Serve ``GET /memory_report`` in the GPU memory monitor's full mode.

        A report exposes process IDs, other processes' device usage and, in
        stack mode, source paths, and each request makes every rank build a
        report next to its executor loop. The route therefore takes the
        runtime-control request signing, like ``/memory_status``, and exists
        only when full mode is requested (for LLM, via
        ``memory_monitor_config``, which folds ``TLLM_MEM_MONITOR`` into it;
        for VisualGen, via ``TLLM_MEM_MONITOR``) and a runtime-control key is
        set. Sleep mode is not needed. The key is the server's
        ``runtime_control_api_key`` or, failing that,
        ``TRTLLM_RUNTIME_CONTROL_API_KEY``. With several frontends the route
        is not served, since each frontend keeps its own replay cache. The
        frontend is rank 0 and serves every rank's report, so
        ``TLLM_MEM_MONITOR_RANKS`` does not decide whether it exists.
        """
        from tensorrt_llm._torch.memory.monitor.settings import (
            full_mode_in, full_mode_requested)

        args = getattr(self.generator, "args", None)
        is_visual_gen = getattr(self, "_is_visual_gen", False)
        if is_visual_gen:
            if not full_mode_requested():
                return
        elif not full_mode_in(getattr(args, "memory_monitor_config", None)):
            return
        api_key = (self._runtime_control_api_key
                   or envs.TRTLLM_RUNTIME_CONTROL_API_KEY)
        if not api_key:
            api_name = ("VisualGen.get_memory_report()"
                        if is_visual_gen else "LLM.get_memory_report()")
            logger.info(
                "GET /memory_report is not served: set "
                "TRTLLM_RUNTIME_CONTROL_API_KEY to serve it with signed "
                f"requests. {api_name} returns the same reports.")
            return
        if getattr(args, "num_serve_frontends", 1) > 1:
            logger.info(
                "GET /memory_report is not served with num_serve_frontends > "
                "1: request signing keeps its replay cache per frontend.")
            return
        self._runtime_control_api_key = api_key
        self.app.add_api_route(
            "/memory_report",
            self.memory_report,
            methods=["GET"],
            dependencies=[Depends(self._require_runtime_control_auth)])

    def _register_runtime_control_routes(self) -> None:
        if not self._enable_runtime_control_endpoints:
            return

        dependencies = [Depends(self._require_runtime_control_auth)]
        self.app.add_api_route("/release_memory",
                               self.runtime_release_memory,
                               methods=["POST"],
                               dependencies=dependencies)
        self.app.add_api_route("/resume_memory",
                               self.runtime_resume_memory,
                               methods=["POST"],
                               dependencies=dependencies)
        self.app.add_api_route("/memory_status",
                               self.runtime_memory_status,
                               methods=["GET"],
                               dependencies=dependencies)

    def _register_rl_control_routes(self) -> None:
        if not self._enable_rl_control_endpoints:
            return

        dependencies = [Depends(self._require_rl_control_auth)]
        self.app.add_api_route("/release_memory",
                               self.release_memory,
                               methods=["POST"],
                               dependencies=dependencies)
        self.app.add_api_route("/resume_memory",
                               self.resume_memory,
                               methods=["POST"],
                               dependencies=dependencies)
        self.app.add_api_route("/update_weights",
                               self.update_weights,
                               methods=["POST"],
                               dependencies=dependencies)

    def _init_encode_batcher(self):
        """Create the dynamic batcher shared by encode-only servers.

        The batcher coalesces concurrent requests into a single `llm.encode()`
        call. `encode()` is synchronous; the batcher runs it in
        the default executor so the event loop stays responsive.
        """

        def encode_fn(token_ids_batch):
            # token_ids_batch: list of pre-tokenized token-id lists. encode()
            # returns one EncoderOutput per item, in input order.
            return self.generator.encode(token_ids_batch)

        # Source the batch limits from the encoder executor's resolved limits —
        # the same attributes encode() validates against. LlmArgs.max_seq_len/max_num_tokens default
        # to None and are not written back to args, so reading them from args
        # would leave the batcher's seq-len/token-budget guards inert (typed 400s
        # would never fire) and could let it form a batch encode() then rejects.
        encoder_executor = self.generator._encoder_executor
        self.encode_batcher = EncodeBatcher(
            encode_fn,
            max_batch_size=encoder_executor.max_batch_size,
            max_queue_delay=self._encode_max_queue_delay,
            max_queue_size=self._encode_max_queue_size,
            max_num_tokens=encoder_executor.max_num_tokens,
            max_seq_len=encoder_executor.max_seq_len,
        )

    def register_embedding_routes(self):
        self.app.add_api_route("/v1/embeddings",
                               self.openai_embedding,
                               methods=["POST"])

    @staticmethod
    def _normalize_embedding_input(inp):
        """Normalize EmbeddingRequest.input into a list of items.

        Each item is either a string (to tokenize) or a pre-tokenized token-id
        list. Mirrors the four OpenAI input forms: str | list[str] | list[int] |
        list[list[int]].
        """
        if isinstance(inp, str):
            return [inp]
        if isinstance(inp, list):
            if len(inp) == 0:
                return []
            if isinstance(inp[0], int):
                return [inp]  # a single pre-tokenized input
            return list(inp)  # list of strings or list of token-id lists
        raise TypeError(f"Unsupported embedding input type: {type(inp)}")

    async def openai_embedding(self, request: EmbeddingRequest,
                               raw_request: Request) -> Response:
        try:
            # `dimensions` is a Matryoshka-embedding knob (truncate-then-renormalize
            # a sentence-embedding vector), matching vLLM, which rejects it for
            # non-Matryoshka models. None of the models served here are
            # Matryoshka-trained: BERT classifiers / reward models emit raw
            # [num_labels] / [seq_len, num_labels] tensors, and Qwen3-Embedding emits
            # a fixed-width pooled vector with no nested sub-dimensions. Truncating
            # any of these is meaningless, so reject. (Honoring `dimensions` for a
            # genuinely Matryoshka model would be a fast-follow.)
            if request.dimensions is not None:
                return self.create_error_response(
                    "`dimensions` is only supported by Matryoshka-trained "
                    "text-embedding models; none of the models served by this "
                    "endpoint are Matryoshka-trained.",
                    status_code=HTTPStatus.BAD_REQUEST)

            items = self._normalize_embedding_input(request.input)
            if not items:
                return self.create_error_response("`input` must not be empty.")

            # Tokenize strings via the same input processor used by /v1/completions,
            # honoring add_special_tokens. Pre-tokenized inputs are used as-is.
            sampling_params = SamplingParams(
                add_special_tokens=request.add_special_tokens)
            token_ids_list = []
            for item in items:
                if isinstance(item, str):
                    token_ids, _ = await asyncio.to_thread(
                        self.generator.input_processor, prompt_inputs(item),
                        sampling_params)
                else:
                    token_ids = item
                if not token_ids:
                    return self.create_error_response(
                        "Embedding input must contain at least one token.",
                        status_code=HTTPStatus.BAD_REQUEST)
                token_ids_list.append(token_ids)

            try:
                results = await self.encode_batcher.submit_many(token_ids_list)
            except InputTooLongError as e:
                return self.create_error_response(
                    str(e), status_code=HTTPStatus.BAD_REQUEST)
            except QueueFullError as e:
                return self.create_error_response(
                    str(e), status_code=HTTPStatus.TOO_MANY_REQUESTS)

            data = []
            for idx, encoder_output in enumerate(results):
                # Model-agnostic: serialize whatever per-request tensor encode()
                # emits (classification logits, reward score, pooled vector, ...).
                embedding = encoder_output.logits.flatten().tolist()
                if request.encoding_format == "base64":
                    embedding = base64.b64encode(
                        array.array("f", embedding).tobytes()).decode("utf-8")
                data.append(
                    EmbeddingResponseData(index=idx, embedding=embedding))

            num_prompt_tokens = sum(len(t) for t in token_ids_list)
            usage = EmbeddingUsageInfo(prompt_tokens=num_prompt_tokens,
                                       total_tokens=num_prompt_tokens)
            response = EmbeddingResponse(model=request.model,
                                         data=data,
                                         usage=usage)
            return JSONResponse(content=response.model_dump())
        except Exception as e:
            # Unexpected fault (not a client error): surface as 500, not 400.
            logger.error(traceback.format_exc())
            return self.create_error_response(
                str(e),
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR)

    def register_rerank_routes(self) -> None:
        self.app.add_api_route("/rerank", self.rerank, methods=["POST"])
        self.app.add_api_route("/v1/rerank", self.rerank, methods=["POST"])
        self.app.add_api_route("/v2/rerank", self.rerank_v2, methods=["POST"])

    async def _rerank(self,
                      request: RerankRequest | RerankV2Request) -> Response:
        try:
            if (isinstance(request, RerankV2Request) and request.priority != 0):
                return self.create_error_response(
                    "Only priority=0 is currently supported by the rerank "
                    "server.",
                    status_code=HTTPStatus.BAD_REQUEST)

            if (self._encode_max_queue_size > 0
                    and len(request.documents) > self._encode_max_queue_size):
                return self.create_error_response(
                    f"Number of documents ({len(request.documents)}) exceeds "
                    f"max_queue_size ({self._encode_max_queue_size}). "
                    "Split the documents into smaller requests.",
                    status_code=HTTPStatus.BAD_REQUEST)

            documents = [
                doc if isinstance(doc, str) else doc.text
                for doc in request.documents
            ]
            encoder_executor = self.generator._encoder_executor
            max_prompt_length = min(encoder_executor.max_seq_len,
                                    encoder_executor.max_num_tokens)
            loop = asyncio.get_running_loop()
            try:
                input_builder = await loop.run_in_executor(
                    self._input_proc_executor,
                    functools.partial(
                        Qwen3RerankInputBuilder,
                        tokenizer=self.tokenizer,
                        query=request.query,
                        max_seq_len=max_prompt_length,
                        instruction=request.instruction,
                        max_tokens_per_doc=request.max_tokens_per_doc))
                token_ids_list = await asyncio.gather(*[
                    loop.run_in_executor(
                        self._input_proc_executor,
                        functools.partial(input_builder.build, document))
                    for document in documents
                ])
            except ValueError as e:
                return self.create_error_response(
                    str(e), status_code=HTTPStatus.BAD_REQUEST)

            try:
                for token_ids in token_ids_list:
                    self.encode_batcher.validate_input(token_ids)
                outputs = await asyncio.gather(*[
                    self.encode_batcher.submit(token_ids)
                    for token_ids in token_ids_list
                ])
            except InputTooLongError as e:
                return self.create_error_response(
                    str(e), status_code=HTTPStatus.BAD_REQUEST)
            except QueueFullError as e:
                return self.create_error_response(
                    str(e), status_code=HTTPStatus.TOO_MANY_REQUESTS)

            logits = []
            for output in outputs:
                if output.logits.numel() != 1:
                    raise RuntimeError(
                        "Reranker model must return exactly one logit per "
                        f"document; got shape {tuple(output.logits.shape)}.")
                logits.append(output.logits.reshape(()))
            scored = [
                (index, rerank_probability(logit))
                for index, logit in enumerate(torch.stack(logits).tolist())
            ]
            scored.sort(key=lambda item: item[1], reverse=True)
            if request.top_n is not None and request.top_n > 0:
                scored = scored[:request.top_n]

            if isinstance(request, RerankV2Request):
                response = RerankV2Response(results=[
                    RerankV2Result(index=index, relevance_score=score)
                    for index, score in scored
                ])
                return JSONResponse(content=response.model_dump())

            results = []
            for index, score in scored:
                document = (RerankDocument(text=documents[index])
                            if request.return_documents else None)
                results.append(
                    RerankResult(index=index,
                                 relevance_score=score,
                                 document=document))
            prompt_tokens = sum(len(token_ids) for token_ids in token_ids_list)
            response = RerankResponse(model=self.model,
                                      results=results,
                                      usage=RerankUsageInfo(
                                          prompt_tokens=prompt_tokens,
                                          total_tokens=prompt_tokens))
            return JSONResponse(content=response.model_dump(exclude_none=True))
        except Exception as e:
            logger.error(traceback.format_exc())
            return self.create_error_response(
                str(e),
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR)

    async def rerank(self, request: RerankRequest,
                     raw_request: Request) -> Response:
        del raw_request
        return await self._rerank(request)

    async def rerank_v2(self, request: RerankV2Request,
                        raw_request: Request) -> Response:
        del raw_request
        return await self._rerank(request)

    def register_visual_gen_routes(self):
        """Register routes for diffusion model serving."""
        self.app.add_api_route("/metrics",
                               self.get_iteration_stats,
                               methods=["GET"])

        # Image generation endpoints (OpenAI compatible)
        self.app.add_api_route("/v1/images/generations",
                               self.openai_image_generation,
                               methods=["POST"])
        self.app.add_api_route("/v1/images/edits",
                               self.openai_image_edit,
                               methods=["POST"])
        self.app.add_api_route("/v1/images/{image_id}/content",
                               self.get_image_content,
                               methods=["GET"])

        # Video generation endpoints (Extended OpenAI API)
        # Asynchronous video generation (returns immediately with job metadata, OpenAI API)
        self.app.add_api_route("/v1/videos",
                               self.openai_video_generation_async,
                               methods=["POST"])
        # Synchronous video generation (waits for completion, extended API)
        self.app.add_api_route("/v1/videos/sync",
                               self.openai_video_generation_sync,
                               methods=["POST"])
        # Deprecated alias of /v1/videos/sync, retained for upstream
        # back-compat after the rename; both hit the same sync handler.
        self.app.add_api_route("/v1/videos/generations",
                               self.openai_video_generation_sync,
                               methods=["POST"],
                               deprecated=True)
        # Video management endpoints
        self.app.add_api_route("/v1/videos", self.list_videos, methods=["GET"])
        self.app.add_api_route("/v1/videos/{video_id}",
                               self.get_video_metadata,
                               methods=["GET"])
        self.app.add_api_route("/v1/videos/{video_id}/content",
                               self.get_video_content,
                               methods=["GET"])
        self.app.add_api_route("/v1/videos/{video_id}",
                               self.delete_video,
                               methods=["DELETE"])
        self._register_memory_report_route()

    async def data_transceiver_state(self) -> JSONResponse:
        """Return the serialized DataTransceiverState as base64-encoded JSON."""
        state = self.generator.get_data_transceiver_state()
        if not state:
            return JSONResponse(
                status_code=404,
                content={"error": "No transceiver state available"})
        import base64
        return JSONResponse(content={
            "data_transceiver_state":
            base64.b64encode(state).decode("utf-8")
        })

    def _register_launcher_forwarding_routes(self) -> None:
        """Attached frontends: forward launcher-owned routes (before register_routes())."""
        if self._launcher_forwarder is None:
            return
        for method, path in FORWARDED_ROUTES:
            self.app.add_api_route(path,
                                   self._launcher_forwarder.forward,
                                   methods=[method],
                                   include_in_schema=False)

    def _register_server(self) -> None:
        """Register with the metadata server and/or disagg cluster (launcher only)."""
        if not self._registers_server:
            return
        if self.metadata_server is not None:
            metadata = {
                "model": self.model,
                "version": VERSION,
                "timestamp": datetime.now().isoformat(),
                "server_role": self.server_role.name,
                "url": self.binding_addr
            }
            # TODO: add more metadata
            # Register with ETCD using the existing key format
            self.metadata_server.put(f"trtllm/{self.generator.llm_id}",
                                     metadata)
            logger.info(f"trtllm/{self.generator.llm_id} is registered")

        if self.disagg_cluster_config:
            self.disagg_cluster_storage = create_cluster_storage_client(
                self.disagg_cluster_config.cluster_uri,
                self.disagg_cluster_config.cluster_name,
                internal_request_auth_key=getattr(self,
                                                  "_internal_disagg_auth_key",
                                                  None),
                **self.disagg_cluster_config.cluster_storage_options())
            self.disagg_cluster_worker = DisaggClusterWorker(
                self.server_role, self.host, self.port,
                self.disagg_cluster_config, self.disagg_cluster_storage)

    async def _deregister_server(self) -> None:
        if self.metadata_server is not None:
            self.metadata_server.remove(f"trtllm/{self.generator.llm_id}")
            logger.info(f"trtllm/{self.generator.llm_id} is unregistered")
        if self.disagg_cluster_worker:
            await self.disagg_cluster_worker.deregister_worker()

    def _apply_shared_clock_offset(self, offset: float) -> None:
        self._adjusted_steady_clock.set_reference_offset(offset)
        logger.info(f"Following the launcher's steady clock offset between "
                    f"local and disagg server: {offset} second")

    def _signal_shutdown_once(self, reason: str | None = None) -> bool:
        """Record termination and send SIGINT at most once across fatal paths."""
        lock = getattr(self, "_shutdown_signal_lock", None)
        if lock is not None:
            with lock:
                if getattr(self, "_shutdown_signaled", False):
                    return False
                self._shutdown_signaled = True
        else:
            if getattr(self, "_shutdown_signaled", False):
                return False
            self._shutdown_signaled = True
        if reason:
            logger.error(reason)
        _record_generator_termination(self.generator)
        signal.raise_signal(signal.SIGINT)
        return True

    def _on_launcher_lost(self, error: BaseException) -> None:
        """Watchdog callback: fail requests with EngineDeadError, then shut down.

        Mirrors the fatal-error branch of ``health``.
        """
        executor = self.generator._executor
        if executor is None:  # the LLM already shut down
            return
        executor._set_fatal_error(error)  # keeps only the first error
        if not executor.doing_shutdown:
            self._signal_shutdown_once()

    def _frontend_is_ready(self) -> bool:
        frontend_ready = self._frontend_affinity_ready
        if self._frontend_affinity_ready_path is not None:
            frontend_ready = (frontend_ready
                              and self._frontend_affinity_ready_path.exists())
        return frontend_ready

    def _health_probe(self) -> bool:
        if self._check_health():
            return True
        else:
            # If the engine has a fatal error, trigger server shutdown so the
            # pod doesn't linger as a zombie that accepts connections but never
            # produces tokens.  Uses SIGINT (not SIGTERM) to match the
            # existing CppExecutorError handlers and let uvicorn perform
            # its graceful shutdown sequence.  _signal_shutdown_once ensures we
            # only send SIGINT once across repeated health probes and concurrent
            # engine/launcher-loss callbacks.
            generator = None if self._is_visual_gen else cast(
                Union[LLM, MultimodalEncoder], self.generator)
            fatal_error = (None if generator is None else generator.fatal_error)
            if fatal_error is not None and generator is not None and not generator.shutdown_started:
                self._signal_shutdown_once(
                    "Health check detected fatal engine error, initiating "
                    f"server shutdown: {fatal_error}")
            return False

    async def health_generate(self, raw_request: Request) -> Response:
        """Health check that performs a minimal generation."""
        extra_args = {}
        if self.generator.args.max_beam_width > 1:
            extra_args = dict(
                use_beam_search=True,
                best_of=self.generator.args.max_beam_width,
                n=1,
            )
        try:
            # Create a minimal chat request
            health_request = ChatCompletionRequest(
                messages=[{
                    "role": "user",
                    "content": "hi"
                }],  # Minimal prompt (often > 1 token after tokenization)
                model=self.model,
                max_completion_tokens=1,  # Request only 1 token out
                stream=False,
                temperature=0.0,  # Deterministic output
                **extra_args,
            )

            # Call the chat completion logic
            response = await self.openai_chat(health_request, raw_request)

            # Check if the response indicates success (status code 200)
            if response.status_code == 200:
                return Response(status_code=200,
                                content="Generation health check OK")
            else:
                logger.error(
                    f"Health generate check failed with status code: {response.status_code}"
                )
                try:
                    # Attempt to get body for more details if possible
                    body = response.body if hasattr(
                        response, 'body') else await response.body()
                    logger.error(f"Health generate check response body: {body}")
                except Exception:
                    pass  # Ignore errors trying to get body details
                return Response(status_code=500,
                                content="Generation health check failed")

        except Exception as e:
            logger.error(f"Health generate check encountered exception: {e}")
            return Response(status_code=500,
                            content=f"Generation health check failed: {str(e)}")

    async def get_iteration_stats(self) -> JSONResponse:
        # Visual-gen deployments use a separate iteration-stats producer
        # (see ``DiffusionRemoteClient._iter_stats``).  The LLM PyExecutor
        # stats queue is empty in visual-gen mode, so route /metrics to the
        # visual-gen-shaped producer instead. Each snapshot mirrors LLM
        # field names where it makes sense (numActiveRequests,
        # numQueuedRequests) so downstream consumers that already parse the
        # LLM /metrics shape work for visual-gen with minimal changes.
        if self._is_visual_gen:
            stats = []
            async for stat in self.generator.get_stats_async(timeout=None):
                stats.append(stat)
            return JSONResponse(content=stats)

        # Without iteration stats the engine produces none, so there is
        # nothing to wait for.
        if not getattr(self.generator.args, "enable_iter_perf_stats", True):
            return JSONResponse(content=[])

        # When the background collector loop is active it is the sole
        # consumer of the engine stats queue; serve /metrics from the tee
        # buffer it populates so we do not race it for queue items. Racing
        # caused >80% iteration loss and ~2s per-call latency (nvbug 6102381).
        # The caller receives the stats accumulated since the previous /metrics
        # call (up to iter_stats_max_iterations) and the buffer is cleared.
        if self._iteration_stats_buffer is not None:
            stats = list(self._iteration_stats_buffer)
            self._iteration_stats_buffer.clear()
            return JSONResponse(content=stats)

        # Legacy path: no background collector -> read the queue directly.
        # The read waits up to 2 s for stats inside a blocking executor call,
        # so it runs on the metrics thread; on the event loop it would stall
        # every response being streamed for as long as it waits.
        # One read at a time: a scrape that arrives while a read is in flight
        # returns no stats instead of queueing behind it, so scraping an idle
        # server faster than one read per 2 s cannot build a backlog. A read
        # drains the queue and hands everything to its own scrape, so when two
        # scrapers poll at once, one of them regularly gets an empty list.
        read = self._metrics_stats_read
        if read is not None and (not read.done()
                                 or self._metrics_stats_read_waiting):
            # In flight, or finished with its scrape about to take the stats.
            return JSONResponse(content=[])
        if (read is None or self._metrics_stats_read_consumed
                or read.cancelled()):
            read = asyncio.get_running_loop().run_in_executor(
                self._metrics_stats_executor, self.generator.get_stats, 2)
            self._metrics_stats_read = read
            self._metrics_stats_read_consumed = False
        # Otherwise the last read finished after its scrape went away, and
        # this scrape takes the stats it drained rather than losing them.
        self._metrics_stats_read_waiting = True
        try:
            # Shielded so a scrape that goes away leaves the read running
            # until its thread finishes, and its stats for the next scrape.
            stats = await asyncio.shield(read)
        except RPCError as e:
            # The executor is unreachable, e.g. while it shuts down.
            logger.debug(f"Failed to fetch iteration stats: {e}")
            stats = []
        except Exception:
            # The read failed; the next scrape starts a new one.
            self._metrics_stats_read_consumed = True
            raise
        finally:
            self._metrics_stats_read_waiting = False
        self._metrics_stats_read_consumed = True
        return JSONResponse(content=stats)

    async def get_energy_metrics(self) -> JSONResponse:
        if self.energy_monitor is None:
            return JSONResponse(
                content={"error": "Energy monitoring is not available"},
                status_code=503)
        total_energy = self.energy_monitor.get_current_energy()
        if total_energy is None:
            return JSONResponse(content={"error": "Failed to read GPU energy"},
                                status_code=503)
        return JSONResponse(
            content={
                "total_energy_j": round(total_energy, 4),
                "query_time": time.perf_counter(),
            })

    async def set_steady_clock_offset(
            self, offset: Annotated[float, Body(embed=True)]) -> Response:
        self._adjusted_steady_clock.set_reference_offset(offset)
        logger.info(
            f"The steady clock offset between local and disagg server: {offset} second"
        )
        # Multi-frontend launcher: every frontend stamps perf metrics with it.
        if self._shared_clock_offset is not None:
            try:
                self._shared_clock_offset.publish(offset)
            except OSError as e:
                logger.error(
                    f"Failed to share the steady clock offset with the "
                    f"attached frontends: {e}")
                return Response(status_code=500, content=str(e))
        return Response(status_code=200)

    async def get_steady_clock_offset(self) -> JSONResponse:
        # The calibrated offset is applied to AdjustedSteadyClock, whose source
        # is the rank-adjusted global clock. Sample that same clock here so a
        # process-global offset is not counted twice in emitted metrics.
        receive_ts = get_global_steady_clock_now_in_seconds()
        await asyncio.sleep(0.2)
        transmit_ts = get_global_steady_clock_now_in_seconds()
        return JSONResponse(content={
            "receive_ts": receive_ts,
            "transmit_ts": transmit_ts
        })

    async def get_kv_cache_events(self) -> JSONResponse:
        events = []
        try:
            async for event in self.generator.get_kv_cache_events_async(0):
                events.append(event)
        except (IndexError, asyncio.QueueEmpty):
            # queue is empty, no more events
            pass
        return JSONResponse(content=events)

    async def _extract_metrics(self, res: RequestOutput, raw_request: Request):
        if not res.finished:
            return
        if self._collect_perf_metrics:
            if raw_request and not getattr(raw_request.state,
                                           "server_first_token_time", None):
                raw_request.state.server_first_token_time = (
                    self._adjusted_steady_clock.now())
            record = build_request_metrics_record(
                res, raw_request, adjusted_clock=self._adjusted_steady_clock)
            if record is not None and raw_request is not None:
                raw_request.state.perf_metrics_records.append(record)
        if self.metrics_collector:
            records = getattr(res, "candidate_metric_records", None)
            if records:
                for record in records:
                    self.metrics_collector.emit(record)
            elif res.candidate_metrics:
                for candidate_m in res.candidate_metrics:
                    self.metrics_collector.log_request_metrics_dict(candidate_m)
            elif res.metrics_dict:
                # Fallback for paths that populate metrics_dict directly
                # (e.g. PostprocWorker).
                self.metrics_collector.log_request_metrics_dict(
                    res.metrics_dict)
            # Note: Iteration stats are collected by the background _iteration_stats_collector_loop task
            # Wake up the stats collector to drain iteration stats
            # The collector only runs with enable_iter_perf_stats.
            if self._iteration_stats_collector_task is not None:
                self._iteration_stats_wakeup_event.set()

    async def _create_chat_response(
        self,
        promise: RequestOutput,
        postproc_params: PostprocParams,
        raw_request: Request,
        disaggregated_params: Optional[LlmDisaggregatedParams] = None
    ) -> ChatCompletionResponse:
        await promise.aresult()
        if promise.error is not None:
            raise RuntimeError(f"Generation failed: {promise.error}")
        chat_response = self._postproc.apply(promise, postproc_params)

        if disaggregated_params is not None and disaggregated_params.request_type == "context_only":
            chat_response.prompt_token_ids = promise.prompt_token_ids

        if disaggregated_params is not None and chat_response.choices[
                0].disaggregated_params is None:
            raise ValueError(
                f"disaggregated_params is not set in the response for request"
                f" {disaggregated_params.disagg_request_id}")

        if not is_context_only_disagg_params(disaggregated_params):
            chat_response = redact_response_opaque_state(chat_response)

        await self._extract_metrics(promise, raw_request)
        return chat_response

    async def _iteration_stats_collector_loop(self):
        """Background task that continuously collects iteration statistics from the LLM engine.

        This task runs in the background for the lifetime of the server and drains iteration
        stats from the engine's stats queue, logging every stat to Prometheus.  Gauges
        (kv_cache_hit_rate, kv_cache_utilization, kv_cache_iter_reuse_rate) are naturally
        overwritten with the latest value, while counters (missed_blocks_total,
        gen_alloc_blocks_total, etc.) must be incremented by *every* per-iteration delta
        to remain accurate.  Logging only the latest stat would drop counter deltas from
        earlier iterations and could leave gauges unset if the latest iteration had no
        context-phase activity.

        The task sleeps when idle and is woken up via _iteration_stats_wakeup_event when
        requests complete.

        The loop will continue until the task is cancelled during server shutdown.
        """
        try:
            logger.info("Iteration stats collector loop started")
            while True:
                # Wait for signal that requests have completed and stats may
                # be available (a multi-frontend launcher also polls).
                woken_by_timer = False
                try:
                    await asyncio.wait_for(
                        self._iteration_stats_wakeup_event.wait(),
                        timeout=self._iteration_stats_poll_interval)
                except asyncio.TimeoutError:
                    woken_by_timer = True

                # Clear the event for next wakeup
                self._iteration_stats_wakeup_event.clear()

                # Drain all available iteration stats and log each one to Prometheus.
                # The fetch blocks for up to its timeout, so it runs on the
                # metrics thread, which /metrics leaves idle while this loop runs.
                try:
                    # A timer wakeup (multi-frontend launcher poll) reads
                    # without waiting on local executors; on external gRPC
                    # engines, pass a bounded positive timeout so periodic
                    # GetIterationStats/GetLoad fallback still runs when the
                    # session does not push stats.
                    poll_timeout = (0 if woken_by_timer
                                    and not self._is_external_grpc_engine() else
                                    0.5)
                    for llm_stat in await asyncio.get_running_loop(
                    ).run_in_executor(self._metrics_stats_executor,
                                      self.generator.get_stats, poll_timeout):
                        self._record_iteration_stat(llm_stat)
                except Exception as e:
                    # Log errors but continue collecting stats
                    logger.error(f"Error collecting iteration stats: {e}\n"
                                 f"{traceback.format_exc()}")
                    # Brief sleep to avoid tight loop on persistent errors
                    await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            logger.info("Iteration stats collector loop cancelled")
            raise

    def _apply_spec_decode_stats_opt_in(self,
                                        postproc_args: PostprocArgs) -> None:
        """Enable per-request spec-decode stats when the server opted in.

        Server-side only, deliberately: per_request_spec_decode_stats in the
        YAML config is the entire opt-in, and a client sends nothing extra.
        This differs from return_perf_metrics, which additionally requires a
        per-request X-TRTLLM-return-metrics header.

        The reason is that benchmarking clients discover this payload by shape
        rather than being told which engine they are talking to -- requiring a
        vendor-specific request header would mean the client has to know it is
        talking to TensorRT-LLM before it can find out, which it does not. The
        cost stays opt-in because an operator who does not set the YAML field
        pays nothing, and one who does has asked for exactly this.
        """
        # getattr: servers built without __init__ (object.__new__, as tests
        # do) must behave as not opted in rather than fail every request.
        if not getattr(self, "_per_request_spec_decode_stats", False):
            return
        postproc_args.return_spec_decode_stats = True
        postproc_args.spec_decode_num_spec_tokens = getattr(
            self, "_spec_decode_num_spec_tokens", None)

    def _record_iteration_stat(self, llm_stat: dict) -> None:
        self.metrics_collector.emit(
            PerfMetricsCollector.collect_iteration(llm_stat))
        # Tee into the /metrics snapshot buffer so the HTTP handler can serve
        # without competing for the engine queue (nvbug 6102381).
        if self._iteration_stats_buffer is not None:
            self._iteration_stats_buffer.append(llm_stat)

    def _check_prompt_embeds_allowed(
            self,
            disaggregated_params: Optional[LlmDisaggregatedParams]) -> None:
        """Reject a prompt_embeds request this server cannot serve."""
        # Disaggregated workers are launched without the flag, so the request
        # type is checked first.
        if (disaggregated_params is not None and
                disaggregated_params.request_type != "context_and_generation"):
            raise ValueError(
                "prompt_embeds is not supported with disaggregated serving.")
        if not self.enable_prompt_embeds:
            raise ValueError(DISABLED_MESSAGE)

    def _check_chat_prompt_embeds(
            self, request: ChatCompletionRequest,
            disaggregated_params: Optional[LlmDisaggregatedParams]) -> None:
        """Reject a chat request whose options cannot apply to prompt_embeds parts."""
        self._check_prompt_embeds_allowed(disaggregated_params)
        input_processor = getattr(self.generator, "input_processor", None)
        if input_processor is not None and not isinstance(
                input_processor, DefaultInputProcessor):
            # Parts are placed with the text tokenizer, which these models
            # (VLMs among them) do not prompt through.
            raise ValueError(
                "prompt_embeds content parts are not supported on "
                "/v1/chat/completions for this model (its prompts are "
                f"processed by {type(input_processor).__name__}); send the "
                "embeddings as prompt_embeds to /v1/completions instead.")
        if request.prompt_token_ids is not None or request.prompt_token_ids_b64:
            raise ValueError(
                "prompt_embeds parts cannot be combined with prompt_token_ids.")
        if request.truncate_prompt_tokens is not None:
            raise ValueError(
                "truncate_prompt_tokens is not supported with prompt_embeds parts."
            )
        if request.echo:
            raise ValueError("echo is not supported with prompt_embeds parts.")
        if request.mm_processor_kwargs:
            raise ValueError(
                "mm_processor_kwargs is not supported with prompt_embeds parts."
            )

    async def _decode_prompt_embeds(self,
                                    payloads: List[str]) -> List[torch.Tensor]:
        """Decode a request's prompt_embeds payloads off the event loop."""
        decode = functools.partial(decode_prompt_embeds,
                                   payloads,
                                   max_bytes=self._prompt_embeds_max_bytes,
                                   hidden_size=model_hidden_size(
                                       self.model_config))
        return await asyncio.get_running_loop().run_in_executor(
            self._input_proc_executor, decode)

    async def _run_input_processor(
        self,
        process: Callable[[], _InputProcessingResult],
    ) -> _InputProcessingResult:
        """Run preprocessing with separate thread queue and execution times."""
        loop = asyncio.get_running_loop()
        queued = _start_input_processing()
        if queued is None:
            return await loop.run_in_executor(self._input_proc_executor,
                                              process)

        def run() -> _InputProcessingResult:
            _record_input_processing("processor_queue", queued)
            with _time_input_processing("processor"):
                return process()

        return await loop.run_in_executor(self._input_proc_executor,
                                          copy_context().run, run)

    async def openai_chat(self, request: ChatCompletionRequest,
                          raw_request: Request) -> Response:
        assert not _is_visual_gen_instance(self.generator)

        def get_role() -> str:
            if request.add_generation_prompt:
                role = "assistant"
            else:
                role = request.messages[-1]["role"]
            return role

        async def chat_stream_generator(
                promise: RequestOutput,
                postproc_params: PostprocParams) -> AsyncGenerator[str, None]:
            try:
                first_response = await anext(promise)
                raw_request.state.server_first_token_time = self._adjusted_steady_clock.now(
                )
                pp_results = self._postproc.apply(first_response,
                                                  postproc_params)
                for pp_res in pp_results:
                    yield pp_res
                # Making sure we can handle the situation where there is only one response
                res = first_response
                async for res in promise:
                    pp_results = self._postproc.apply(res, postproc_params)
                    for pp_res in pp_results:
                        yield pp_res
                yield "data: [DONE]\n\n"
                await self._extract_metrics(res, raw_request)
                nvtx_mark("generation ends")
            except Exception:
                # Only failures are logged: a consumer that stops reading closes
                # the stream with GeneratorExit, and a client that disconnects
                # cancels it, and neither is an error of this stream.
                logger.error(sanitize_opaque_state_text(traceback.format_exc()))
                raise

        input_started = _start_input_processing()
        try:
            # Extension preprocessing, the required-tool check and tool dumping
            # are the first stage of the shared prompt-preparation pipeline.
            render_resources = RenderResources.from_server(self)
            extension = render_resources.extension
            tool_dicts = prepare_chat_request(request,
                                              render_resources).tool_dicts
            # Message-level (dynamic) tools are a model extension (Kimi API);
            # only models whose extension declares them render them, so other
            # models keep ignoring the key entirely.
            dynamic_tools = extension.dynamic_tools(request.messages)
            dynamic_tool_params: List[ChatCompletionToolsParam] = []
            if dynamic_tools:
                try:
                    dynamic_tool_params = [
                        ChatCompletionToolsParam.model_validate(tool)
                        for tool in dynamic_tools
                    ]
                except ValidationError as e:
                    raise ValueError(
                        f"Invalid message-level tool declaration: {e}") from e
            all_tools = (request.tools or []) + dynamic_tool_params
            required_mode = extension.required_tool_choice_mode()
            required_tool_grammar = (request.tool_choice == "required"
                                     and required_mode
                                     in ("grammar", "prefer_grammar"))
            template_fallback = (required_mode == "prefer_grammar"
                                 and not any(tool.function.strict
                                             for tool in all_tools))
            conversation: List[ConversationMessage] = []
            # Pass the model vocabulary size so ``logit_bias`` can be
            # expanded into an embedding bias tensor in the sampler.
            vocab_size = getattr(self.tokenizer.tokenizer,
                                 "vocab_size", None) or getattr(
                                     self.tokenizer, "vocab_size", None)
            sampling_params = request.to_sampling_params(
                vocab_size=self._logit_bias_vocab_size(),
                gather_generation_logits=self.generator.args.
                gather_generation_logits,
                reasoning_parser=self.generator.args.reasoning_parser,
                backend=self.generator.args.backend,
                sampled_token_logprobs_only=self._one_model_spec_dec_enabled())
            if required_tool_grammar:
                try:
                    _validate_required_tool_grammar_request(
                        request,
                        sampling_params,
                        guided_decoding_backend=self.generator.args.
                        guided_decoding_backend,
                        tool_parser=self.tool_parser,
                        reasoning_parser=self.generator.args.reasoning_parser,
                        has_dynamic_tools=bool(dynamic_tools))
                except ValueError as e:
                    if not template_fallback:
                        raise
                    # The chat template still asks for the call.
                    logger.warning_once(
                        "tool_choice='required' is requested through the chat "
                        f"template, not enforced by a grammar: {e}",
                        key=f"required_tool_choice_without_grammar: {e}")
                    required_tool_grammar = False
            # A model whose own grammar forces a required or named call takes
            # it here, in place of the begin prefix and the required-tool modes
            # below.
            forced_tool_decoding = None
            if request.tool_choice == "required" or isinstance(
                    request.tool_choice, ChatCompletionNamedToolChoiceParam):
                forced_tool_decoding = extension.forced_tool_call_decoding(
                    request,
                    self.tokenizer,
                    tool_parser=self.tool_parser,
                    guided_decoding_backend=self.generator.args.
                    guided_decoding_backend)
            if forced_tool_decoding is not None:
                if sampling_params.guided_decoding is not None:
                    raise ValueError(
                        "Required or named tool calls cannot be combined with "
                        "response_format.")
                sampling_params.guided_decoding = forced_tool_decoding
            elif (request.tool_choice == "required"
                  and required_mode == "native"):
                # Only the extension's grammar enforces "required" here; without
                # it the request would silently degrade to "auto".
                raise ValueError(
                    "tool_choice='required' is not supported for this model.")
            # Pre-render, so the mode may be unresolved. Safe because the
            # boundary lookup reads the parser class attributes, not the
            # branch `__init__` picked.
            add_thinking_budget_logits_processor(
                sampling_params,
                reasoning_parser=self.generator.args.reasoning_parser,
                tokenizer=self.tokenizer,
                chat_template_kwargs=request.chat_template_kwargs,
            )
            # Resolve a named tool_choice (OpenAI spec / Azure compat):
            #   tool_choice = {"type": "function", "function": {"name": "X"}}
            # forces the model to call exactly function X. We honor this by
            # (a) prefix-injecting the tool parser's ``begin`` string into the
            # rendered chat prompt so the model starts generation already inside
            # a tool call, and (b) constraining the generated arguments with
            # plain JSON-schema guided decoding. The post-processor then
            # synthesizes the resulting ``tool_calls`` entry. Unlike the
            # ``triggered_tags`` structural-tag path used for ``strict`` tools,
            # this path is mandatory by construction — the model cannot escape
            # the tool call.
            forced_tool_name = None
            forced_tool_begin_prefix = None
            if forced_tool_decoding is None and isinstance(
                    request.tool_choice, ChatCompletionNamedToolChoiceParam):
                if not request.tools:
                    return self.create_error_response(
                        message=("tool_choice with a named function requires "
                                 "`tools` to be set."),
                        err_type="BadRequestError",
                        status_code=HTTPStatus.BAD_REQUEST)
                if (request.prompt_token_ids is not None
                        or request.prompt_token_ids_b64):
                    # Tokenizing and concatenating the ``begin_prefix`` onto a
                    # pre-tokenized prompt correctly across all tokenizers is
                    # fragile (token-boundary issues with special tokens).
                    # Reject the combination explicitly until there is a
                    # demonstrated use case.
                    #
                    # ``prompt_token_ids_b64`` must be checked here too: it is
                    # only decoded into ``prompt_token_ids`` further below, so
                    # testing ``prompt_token_ids`` alone lets a base64 request
                    # through to the pre-tokenized branch, where the begin
                    # prefix is never appended.
                    return self.create_error_response(
                        message=("tool_choice with a named function is not "
                                 "supported alongside `prompt_token_ids`; pass "
                                 "`messages` instead."),
                        err_type="BadRequestError",
                        status_code=HTTPStatus.BAD_REQUEST)
                if sampling_params.guided_decoding is not None:
                    # A named tool_choice is mandatory by construction: the
                    # begin prefix plus a JSON-schema constraint force the
                    # model into exactly this call. That cannot coexist with a
                    # client-supplied guided-decoding mode (``response_format``
                    # and friends), which constrains the assistant *content*
                    # instead. Honouring only one of them silently would either
                    # ignore an explicit instruction or emit a tool call whose
                    # arguments are unconstrained text, so reject instead.
                    return self.create_error_response(
                        message=("tool_choice with a named function cannot be "
                                 "combined with `response_format` or other "
                                 "guided-decoding settings."),
                        err_type="BadRequestError",
                        status_code=HTTPStatus.BAD_REQUEST)
                if (self.generator.args.guided_decoding_backend is None
                        and not _parser_extracts_forced_tool_calls(
                            self.tool_parser)):
                    # Parsers that extract forced calls from their own markup
                    # need no grammar, so this only applies to the constrained
                    # path below.
                    #
                    # The forced path is only mandatory because a JSON-schema
                    # grammar constrains what follows the begin prefix. With no
                    # guided-decoding backend configured that grammar is never
                    # built and the per-request params are silently dropped, so
                    # the prefix alone would be left "forcing" the call: the
                    # model completes the arguments, closes the tool-call
                    # object itself and keeps generating, and the whole tail
                    # ends up reported as ``function.arguments``. Fail loudly
                    # instead of returning a tool call whose arguments are
                    # unconstrained text.
                    return self.create_error_response(
                        message=(
                            "tool_choice with a named function requires the "
                            "server to be started with a guided decoding "
                            "backend (set `guided_decoding_backend` to "
                            "'xgrammar' or 'llguidance')."),
                        err_type="BadRequestError",
                        status_code=HTTPStatus.BAD_REQUEST)
                forced_tool_name = request.tool_choice.function.name

            reasoning_parser_name = self.generator.args.reasoning_parser
            sampling_params._omit_chat_eos = extension.omit_chat_eos
            _configure_parser_special_token_decoding(
                sampling_params,
                reasoning_parser_name=reasoning_parser_name,
                tool_parser_name=self.tool_parser,
                has_tools=bool(request.tools) or bool(dynamic_tools))
            if self.tool_parser and all_tools:
                # Apply tool constraints via structural tags when requested by
                # the client or parser default (unless response_format already
                # sets guided decoding). Dynamic tools must be in the grammar
                # too, or their calls would be masked out.
                if sampling_params.guided_decoding is None and not required_tool_grammar:
                    if (forced_tool_name is not None
                            and _parser_extracts_forced_tool_calls(
                                self.tool_parser)):
                        # This parser handles forced calls by extracting them
                        # from its own native markup (see
                        # ``BaseToolParser.extracts_forced_tool_calls``), so
                        # there is no grammar to build and none is needed. Leave
                        # the prompt and sampling params alone; the
                        # post-processor runs the parser and takes the call from
                        # there. Falling through to the grammar path below would
                        # reject these parsers outright, because none of them
                        # supports structural tags.
                        pass
                    elif forced_tool_name is not None:
                        # Forced-call path: build the begin-prefix + JSON-schema
                        # guided decoding. The prefix is injected into the
                        # prompt after ``apply_chat_template`` below.
                        try:
                            forced_tool_begin_prefix, forced_guided = (
                                _build_forced_tool_call_decoding(
                                    request.tools, self.tool_parser,
                                    forced_tool_name))
                        except ValueError as e:
                            return self.create_error_response(
                                message=str(e),
                                err_type="BadRequestError",
                                status_code=HTTPStatus.BAD_REQUEST)
                        sampling_params.guided_decoding = forced_guided
                    elif request.tool_choice != "none":
                        # Strict-tools path: structural tags with triggered_tags
                        # semantics; the parser may supply a default for omitted strict.
                        guided_backend = self.generator.args.guided_decoding_backend
                        parser_cls = ToolParserFactory.parsers.get(
                            self.tool_parser.lower())
                        if (parser_cls is not None
                                and parser_cls.applies_strict_tool_default()
                                and guided_backend == "xgrammar"
                                and any(t.function.strict is None
                                        and t.function.parameters
                                        for t in all_tools)):
                            # Pre-compiling server-default client schemas can
                            # take seconds for nested schemas; keep it off the
                            # event loop.
                            build_strict = functools.partial(
                                _build_tool_strict_guided_decoding_params,
                                all_tools,
                                self.tool_parser,
                                guided_decoding_backend=guided_backend)
                            strict_guided = await asyncio.get_running_loop(
                            ).run_in_executor(self._input_proc_executor,
                                              build_strict)
                        else:
                            strict_guided = _build_tool_strict_guided_decoding_params(
                                all_tools,
                                self.tool_parser,
                                guided_decoding_backend=guided_backend)
                        if strict_guided is not None:
                            sampling_params.guided_decoding = strict_guided
            elif forced_tool_name is not None:
                # tools were provided but the server has no tool_parser configured.
                return self.create_error_response(
                    message=("tool_choice with a named function requires the "
                             "server to be started with --tool_parser."),
                    err_type="BadRequestError",
                    status_code=HTTPStatus.BAD_REQUEST)
            # At most one tool call per turn (also Anthropic's
            # disable_parallel_tool_use): generation ends after the first call
            # where the tool-call format allows it; elsewhere this is accepted
            # and said once.
            single_call_stops: tuple[str, ...] = ()
            if (request.parallel_tool_calls is False and all_tools
                    and request.tool_choice != "none"):
                stops = _single_tool_call_stops(self.tool_parser)
                client_stops = sampling_params.stop
                if isinstance(client_stops, str):
                    client_stops = [client_stops]
                client_stops = set(client_stops or [])
                if stops and _stop_after_first_tool_call(
                        sampling_params, stops):
                    # A stop the request lists itself keeps its stop reason.
                    single_call_stops = tuple(stop for stop in stops
                                              if stop not in client_stops)
                else:
                    logger.warning_once(
                        "'parallel_tool_calls=false' is accepted but not "
                        "enforced when the tool-call format has no text that "
                        "ends a single call, or when the request's own stop "
                        "strings are left out of the output; the model may "
                        "still emit several tool calls in one turn.",
                        key="chat_parallel_tool_calls_unenforced")
            postproc_args = ChatPostprocArgs.from_request(request)
            postproc_args.single_call_stops = single_call_stops
            self._apply_spec_decode_stats_opt_in(postproc_args)
            # Some models' prompt-token accounting excludes trailing rendered
            # tokens (kimi_k3: the generation channel opener); the model still
            # sees the full prompt. count_tokens leaves out the same tokens.
            postproc_args.num_prompt_tokens_offset = (
                prompt_tokens_excluded_from_usage(request, render_resources))
            if dynamic_tool_params:
                # The tool parser must see dynamic tools to recognize their
                # calls in the model output.
                postproc_args.tools = (postproc_args.tools
                                       or []) + dynamic_tool_params
            self._validate_internal_disagg_request(request, raw_request)
            disaggregated_params = to_llm_disaggregated_params(
                request.disaggregated_params)

            # A generation-only worker already has prompt_token_ids with the
            # placeholders expanded and the KV behind them over the
            # transceiver, so the media still on the relayed messages is not
            # its to resolve.
            #
            # Decided before the fetch rather than after it: resolving
            # downloads and decodes every item a second time, and fails
            # outright on a reference only the context worker could read --
            # a node-local path, or a single-use or expired URL.
            #
            # prompt_token_ids_b64 counts too; it is decoded into
            # prompt_token_ids further below.
            resolve_media = not (disaggregated_params is not None
                                 and disaggregated_params.request_type
                                 == "generation_only" and
                                 (request.prompt_token_ids is not None
                                  or request.prompt_token_ids_b64))

            prompt_embeds_parts: List[ChatPromptEmbedsPart] = []
            try:
                conversation, mm_coroutines, mm_placeholder_counts, mm_item_order = parse_chat_messages_coroutines(
                    request.messages,
                    self.model_config,
                    self.multimodal_server_config,
                    request_media_io_kwargs=request.media_io_kwargs,
                    processor=self._media_processor,
                    mm_processor_kwargs=request.mm_processor_kwargs,
                    resolve_media=resolve_media,
                    prompt_embeds_parts=prompt_embeds_parts,
                )
            except ValidationError:
                # ValidatorIterator rejects extra fields; fall back to raw JSON.
                raw_body = await raw_request.json()
                raw_messages = raw_body.get("messages", [])
                prompt_embeds_parts = []
                conversation, mm_coroutines, mm_placeholder_counts, mm_item_order = parse_chat_messages_coroutines(
                    raw_messages,
                    self.model_config,
                    self.multimodal_server_config,
                    request_media_io_kwargs=request.media_io_kwargs,
                    processor=self._media_processor,
                    mm_processor_kwargs=request.mm_processor_kwargs,
                    resolve_media=resolve_media,
                    prompt_embeds_parts=prompt_embeds_parts,
                )

            prompt_embeds_rows = None
            if prompt_embeds_parts:
                try:
                    self._check_chat_prompt_embeds(request,
                                                   disaggregated_params)
                    prompt_embeds_rows = await self._decode_prompt_embeds(
                        [part.data for part in prompt_embeds_parts])
                except Exception:
                    # Run the tracker's coroutine so it closes the loads it
                    # parked.
                    await mm_coroutines
                    raise

            # Decode base64 int32 prompt_token_ids relayed by the orchestrator.
            pre_tokenized_prompt: Any = request.prompt_token_ids
            if pre_tokenized_prompt is None and request.prompt_token_ids_b64:
                import numpy as np
                pre_tokenized_prompt = np.frombuffer(base64.b64decode(
                    request.prompt_token_ids_b64),
                                                     dtype=np.int32).copy()

            rendered_prompt = None
            mm_data: Any = None
            mm_embeddings: Any = None
            if pre_tokenized_prompt is not None:
                prompt = pre_tokenized_prompt
            else:
                # Render (and append the forced named-tool prefix, see
                # ``_build_forced_tool_call_decoding``) while the media loads,
                # or once it has loaded for a renderer that needs it.
                # Tokenization stays with the engine's input processor, except
                # that a tokenizer-native renderer's own ids are taken: it
                # keeps control-token strings in message content as text, and
                # encoding its rendered string would not. Allowed with raw media
                # only when the input processor expands placeholders in token
                # IDs directly.
                rendered, (
                    mm_data,
                    mm_embeddings) = await render_conversation_with_media(
                        render_resources,
                        mm_coroutines,
                        conversation=conversation,
                        mm_placeholder_counts=mm_placeholder_counts,
                        add_generation_prompt=request.add_generation_prompt,
                        tools=tool_dicts,
                        documents=request.documents,
                        chat_template=request.chat_template,
                        chat_template_kwargs=request.chat_template_kwargs,
                        injected_chat_template_kwargs=request.
                        injected_chat_template_kwargs,
                        forced_prefix=forced_tool_begin_prefix,
                        prefer_native_ids=prefer_native_ids_for_chat(
                            conversation,
                            render_resources.input_processor,
                            disaggregated_params=disaggregated_params,
                        ),
                        add_special_tokens=request.add_special_tokens,
                        truncate_prompt_tokens=request.truncate_prompt_tokens,
                        allow_i32_array=True,
                    )
                # Captured before any forced-tool prefix (or from the decoded
                # suffix of native token IDs) for resolve_prefilled_thinking().
                rendered_prompt = rendered.template_text
                if rendered.text is None:
                    if forced_tool_begin_prefix is not None:
                        # The prefix is text; appending it to rendered token
                        # ids would need a re-encode that loses control tokens.
                        raise ValueError(
                            "tool_choice with a named function is not "
                            "supported for this model, whose chat template "
                            "renders token ids.")
                    prompt = (rendered.token_ids_i32 if rendered.token_ids_i32
                              is not None else rendered.token_ids)
                else:
                    prompt = rendered.text
                if prompt_embeds_parts:
                    if rendered.text is None:
                        raise ValueError(
                            "prompt_embeds parts are not supported for models "
                            "whose chat renderer returns token ids.")
                    prompt = await self._run_input_processor(
                        functools.partial(
                            _prepare_chat_embeds,
                            rendered.text,
                            prompt_embeds_parts,
                            prompt_embeds_rows,
                            render_resources,
                            request.add_special_tokens,
                        ))
                    prompt_embeds_rows = None
            import numpy as _np
            prompt = ({
                "prompt_token_ids": prompt
            } if isinstance(prompt, _np.ndarray) and prompt.ndim == 1 else
                      prompt_inputs(prompt))

            if pre_tokenized_prompt is not None:
                mm_data, mm_embeddings = await mm_coroutines
            if mm_data or mm_embeddings:
                # Multimodal input processors expand placeholders into Python lists;
                # convert a pre-tokenized int32 ndarray so list elements stay Python ints.
                token_ids = prompt.get("prompt_token_ids") if isinstance(
                    prompt, dict) else None
                if isinstance(token_ids, _np.ndarray):
                    prompt["prompt_token_ids"] = token_ids.tolist()
            if mm_data:
                self._attach_multimodal_data(prompt, request, mm_data,
                                             mm_item_order)
            if mm_embeddings:
                prompt["multi_modal_embeddings"] = mm_embeddings
            if mm_data and mm_embeddings:
                raise ValueError(
                    "Passing 'multi_modal_data' and 'multi_modal_embeddings' at the same time is not supported."
                )

            if request.mm_processor_kwargs:
                prompt["mm_processor_kwargs"] = request.mm_processor_kwargs

            thinking = None
            postproc_args.reasoning_parser = self.generator.args.reasoning_parser
            # Templates that prefill <think>/</think> leave the marker in the
            # prompt, so the request kwargs alone cannot tell the parser which
            # mode was rendered. Take it from the prompt instead.
            if postproc_args.reasoning_parser and (
                    ReasoningParserFactory.resolves_thinking_from_prompt(
                        postproc_args.reasoning_parser)):
                if rendered_prompt and request.add_generation_prompt:
                    thinking = ReasoningParserFactory.resolve_prefilled_thinking(
                        postproc_args.reasoning_parser, rendered_prompt)
                if (thinking is None
                        and request.disaggregated_params is not None
                        and request.disaggregated_params.resolved_thinking
                        is not None):
                    # Generation worker: consume the mode CTX already resolved
                    # and relayed before attempting local tail decoding.
                    thinking = request.disaggregated_params.resolved_thinking
                elif (thinking is None and rendered_prompt is None
                      and request.add_generation_prompt
                      and self.tokenizer is not None):
                    prompt_ids = prompt.get("prompt_token_ids") if isinstance(
                        prompt, dict) else None
                    if prompt_ids is not None and len(prompt_ids) > 0:
                        tail_ids = prompt_ids[-16:]
                        if hasattr(tail_ids, "tolist"):
                            tail_ids = tail_ids.tolist()
                        tail_text = self.tokenizer.decode(
                            tail_ids, skip_special_tokens=False)
                        thinking = ReasoningParserFactory.resolve_prefilled_thinking(
                            postproc_args.reasoning_parser, tail_text)
                if thinking is None and request.disaggregated_params is not None:
                    _warn_unresolvable_thinking_once(
                        postproc_args.reasoning_parser)
                if thinking is not None:
                    # Both keys, because the parser ORs them: leaving a stale
                    # `thinking` in place would override what we resolved.
                    postproc_args.chat_template_kwargs = {
                        **(request.chat_template_kwargs or {}),
                        "thinking": thinking,
                        "enable_thinking": thinking,
                    }
                    if request.response_format is not None:
                        resolved_guided = (
                            _response_format_to_guided_decoding_params(
                                request.response_format,
                                reasoning_parser=postproc_args.reasoning_parser,
                                chat_template_kwargs=postproc_args.
                                chat_template_kwargs,
                            ))
                        if resolved_guided is not None:
                            sampling_params.guided_decoding = resolved_guided
            if required_tool_grammar:
                required_format = None
                if thinking is not None:
                    parser = ToolParserFactory.create_tool_parser(
                        self.tool_parser)
                    build_required = functools.partial(
                        extension.build_required_structural_tag,
                        parser,
                        all_tools,
                        thinking=thinking)
                    required_format = await asyncio.get_running_loop(
                    ).run_in_executor(self._input_proc_executor, build_required)
                if required_format is not None:
                    sampling_params.guided_decoding = GuidedDecodingParams(
                        structural_tag=required_format.model_dump_json(
                            by_alias=True))
                    postproc_args.tool_parser_grammar_constrained = True
                elif not template_fallback:
                    if thinking is None:
                        raise ValueError(
                            "Cannot resolve required-tool reasoning state from the rendered prompt."
                        )
                    raise ValueError(
                        "The configured tool parser does not support required tools."
                    )
            postproc_args.tool_parser = self.tool_parser
            postproc_args.tool_call_id_type = self.tool_call_id_type
            if conversation and conversation[-1].get(
                    "content") and conversation[-1].get("role") == get_role():
                postproc_args.last_message_content = conversation[-1]["content"]
            postproc_params = PostprocParams(
                post_processor=chat_stream_post_processor
                if request.stream else chat_response_post_processor,
                postproc_args=postproc_args,
            )

            trace_headers = (None if raw_request is None else
                             tracing.extract_trace_headers(raw_request.headers))

            resolve_request_conversation_id(
                request, None if raw_request is None else raw_request.headers)
            conversation_params = to_llm_conversation_params(
                request.conversation_params)
            scheduling_params = self._get_scheduling_params(
                request, raw_request)

            generate_inputs = prompt
            preprocess_fn = getattr(self.generator, "preprocess", None)
            # The chat path already built a PrebuiltPromptEmbeds off the event
            # loop; through preprocess() generate_async would copy and hash it
            # again on the loop, so prompt_embeds go to generate_async directly.
            if preprocess_fn is not None and not prompt_embeds_parts:
                preprocess = functools.partial(preprocess_fn, prompt,
                                               sampling_params,
                                               disaggregated_params)
                if self._tokenization_owners is not None:
                    # A disaggregated context worker gets the sub-agent's
                    # parent id only from the signed header.
                    preprocess = functools.partial(
                        _preprocess_in_conversation,
                        scheduling_params.subagent_affinity_id
                        or get_request_conversation_id(request), preprocess)
                generate_inputs = await self._run_input_processor(preprocess)

            promise = self.generator.generate_async(
                inputs=generate_inputs,
                sampling_params=sampling_params,
                _postproc_params=postproc_params
                if self.postproc_worker_enabled else None,
                streaming=request.stream,
                lora_request=request.lora_request,
                disaggregated_params=disaggregated_params,
                conversation_params=conversation_params,
                cache_salt=request.cache_salt,
                kv_hints=request.kv_hints,
                trace_headers=trace_headers,
                scheduling_params=scheduling_params,
                **self._priority_kwargs(request),
            )
            _record_input_processing("total", input_started)
            input_started = None
            # The engine keeps only the identity of prompt_embeds rows it was given.
            prompt = generate_inputs = None

            asyncio.create_task(self.await_disconnected(raw_request, promise))
            if raw_request is not None:
                # The executor client id, which the perf metrics, the
                # post-processor hook records and the disconnect log carry. A
                # caller that names its reply after the request (the Anthropic
                # route) reads it here; a non-streamed chat completion's own id
                # is random.
                raw_request.state.executor_client_id = promise.request_id
            if not self.postproc_worker_enabled:
                postproc_args.tokenizer = self.tokenizer
                postproc_args.num_prompt_tokens = _prompt_token_count(promise)

            if request.stream:
                response_generator = chat_stream_generator(
                    promise, postproc_params)
                return StreamingResponse(content=response_generator,
                                         media_type="text/event-stream")
            else:
                response = await self._create_chat_response(
                    promise, postproc_params, raw_request, disaggregated_params)
                # Context-only: optionally return prompt_token_ids as a base64
                # int32 buffer (one string) so the disagg orchestrator relays it
                # without materializing the int list on its event loop. The encode
                # runs here on the context worker (1-of-N), not the orchestrator.
                if (request.disaggregated_params is not None and
                        request.disaggregated_params.return_prompt_token_ids_b64
                        and response.prompt_token_ids is not None):
                    import numpy as np
                    response.prompt_token_ids_b64 = base64.b64encode(
                        np.asarray(response.prompt_token_ids,
                                   dtype=np.int32).tobytes()).decode("ascii")
                    response.prompt_token_ids = None
                return JSONResponse(content=response.model_dump())
        except CppExecutorError:
            logger.error(traceback.format_exc())
            # If internal executor error is raised, shutdown the server
            _record_generator_termination(self.generator)
            signal.raise_signal(signal.SIGINT)
        except ValueError as e:
            return self._create_error_response_for_exception(e)
        except Exception as e:
            logger.error(sanitize_opaque_state_text(traceback.format_exc()))
            return self._create_error_response_for_exception(e)
        finally:
            _record_input_processing("total", input_started)

    async def anthropic_messages(self, request: AnthropicMessagesRequest,
                                 raw_request: Request) -> Response:
        """Serve the Anthropic Messages API on top of the openai_chat path.

        The Anthropic request is translated into a ChatCompletionRequest,
        handed to ``openai_chat`` unchanged (chat template, tool parser and
        post-processing are reused verbatim), and the OpenAI-shaped result is
        translated back: JSON body for non-streaming, SSE reframing for
        streaming.
        """
        try:
            chat_request = convert_anthropic_request(request)
        except AnthropicRequestError as e:
            return anthropic_error_response(sanitize_opaque_state_text(str(e)),
                                            "invalid_request_error", 400)
        except ValidationError as e:
            return anthropic_error_response(redact_validation_error(e),
                                            "invalid_request_error", 400)

        response = await self.openai_chat(chat_request, raw_request)
        if response is None:
            return anthropic_error_response("Internal server error",
                                            "api_error", 500)

        # The reply is named after the request (see anthropic_message_id).
        executor_client_id = getattr(raw_request.state, "executor_client_id",
                                     None)
        if isinstance(response, StreamingResponse):
            # A prompt the engine rejects as too long is answered with a 400,
            # not with a stream (see wait_for_stream_start).
            stream = await wait_for_stream_start(response.body_iterator)
            if isinstance(stream, JSONResponse):
                return stream
            return ClosingStreamingResponse(
                content=reframe_openai_stream(stream,
                                              model=self.model,
                                              request_id=executor_client_id),
                media_type="text/event-stream",
            )

        status = getattr(response, "status_code", 500)
        if status != 200:
            try:
                payload = json.loads(response.body)
                message = payload.get("message") or json.dumps(payload)
            except (json.JSONDecodeError, AttributeError):
                message = "Internal server error"
            return anthropic_chat_error_response(message, status)

        try:
            chat_response = ChatCompletionResponse(**json.loads(response.body))
            anthropic_response = convert_chat_response(
                chat_response, request_id=executor_client_id)
        except (AnthropicResponseError, ValidationError, json.JSONDecodeError):
            logger.error("Invalid response from OpenAI chat pipeline:\n"
                         f"{traceback.format_exc()}")
            return anthropic_error_response("Internal server error",
                                            "api_error", 500)
        return JSONResponse(content=anthropic_response.model_dump(
            exclude_none=True))

    async def anthropic_count_tokens(
            self, request: AnthropicCountTokensRequest) -> Response:
        """Report how many input tokens a Messages request would consume.

        The count is taken over the rendered prompt rather than over the raw
        messages, so system blocks, tool definitions and the thinking prefix
        are all included - those are exactly what make a client's own estimate
        drift from the server's.
        """
        try:
            chat_request = convert_anthropic_count_tokens_request(request)
        except AnthropicRequestError as e:
            return anthropic_error_response(str(e), "invalid_request_error",
                                            400)
        except ValidationError as e:
            return anthropic_error_response(str(e), "invalid_request_error",
                                            400)

        try:

            # Both the render and the encode are synchronous and both scale
            # with prompt size. Claude Code calls this before most turns with
            # the whole conversation attached, so running them inline would
            # block the event loop -- and therefore every other in-flight
            # request on this server -- for a full template render plus a
            # tokenizer pass. The chat path avoids this the same way.
            def _count() -> int:
                # The count is over the prompt tokens the chat route would
                # execute: same pipeline, same template, same tokenization.
                resources = RenderResources.from_server(self)
                try:
                    rendered = render_chat(chat_request,
                                           resources,
                                           tokenize=True)
                except (UnsupportedRenderError, HarmonyConversionError):
                    # Media, an own-processor model or an unconvertible Harmony
                    # request: count the text, tools and template without the media.
                    rendered = render_chat_for_length(chat_request, resources)
                # Reported like the chat route's prompt usage, which leaves out
                # the rendered tokens the model extension excludes from it.
                excluded = prompt_tokens_excluded_from_usage(
                    chat_request, resources)
                return max(0, len(rendered.token_ids) - excluded)

            input_tokens = await asyncio.to_thread(_count)
        except Exception:
            logger.error("count_tokens failed to render the prompt:\n"
                         f"{traceback.format_exc()}")
            return anthropic_error_response("Internal server error",
                                            "api_error", 500)

        return JSONResponse(content=AnthropicCountTokensResponse(
            input_tokens=input_tokens).model_dump())

    # -- Message Batches ---------------------------------------------------

    @staticmethod
    def _synthetic_request(body: Dict[str, Any]) -> Request:
        """A Request for work with no client connection behind it.

        The chat path reads ``raw_request.state`` and may re-read the body via
        ``.json()``. A batched request has no live connection, so rather than
        duck-type a stub that drifts as that path evolves, build a real Request
        over a synthetic ASGI scope - anything the chat path can legitimately
        do to a Request keeps working.
        """
        payload = json.dumps(body).encode()

        async def receive() -> Dict[str, Any]:
            return {"type": "http.request", "body": payload, "more_body": False}

        return Request(
            {
                "type": "http",
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/v1/messages",
                "raw_path": b"/v1/messages",
                "query_string": b"",
                "root_path": "",
                "headers": [(b"content-type", b"application/json")],
                "client": None,
                "server": None,
                # PerfMetricsMiddleware seeds state["perf_metrics_records"] on a
                # real connection (see perf_metrics.py). A batched request never
                # passes through the middleware, so seed it here: with
                # return_perf_metrics enabled, _extract_metrics appends to this
                # list unconditionally and every batched request would otherwise
                # die with AttributeError and come back "errored".
                # No socket sits behind this request, so await_disconnected
                # keys off no_client_connection to avoid polling forever on a
                # connection that can never drop.
                "state": {
                    "perf_metrics_records": [],
                    "no_client_connection": True
                },
            },
            receive,
        )

    def _batch_store(self) -> AnthropicBatchStore:
        """Created on first use so servers that never batch pay nothing."""
        if getattr(self, "_anthropic_batch_store", None) is None:
            self._anthropic_batch_store = AnthropicBatchStore(
                runner=self._run_batched_message)
        return self._anthropic_batch_store

    async def _run_batched_message(
            self,
            request: AnthropicMessagesRequest) -> Tuple[str, Dict[str, Any]]:
        """Run one batched Messages request through the ordinary chat path."""
        # Streaming makes no sense for a batch: the result is collected, not
        # watched. Forcing it off here means a client that sets stream=true in
        # params gets a usable message instead of an SSE body in its .jsonl.
        request = request.model_copy(update={"stream": False})
        try:
            chat_request = convert_anthropic_request(request)
        except (AnthropicRequestError, ValidationError) as e:
            return "errored", {
                "type": "invalid_request_error",
                "message": str(e)
            }

        raw_request = self._synthetic_request(
            chat_request.model_dump(exclude_none=True))
        if self._collect_perf_metrics:
            observer = (self.metrics_collector.log_input_processing
                        if self.metrics_collector else None)
            with _input_processing_context(raw_request.scope["state"],
                                           observer):
                response = await self.openai_chat(chat_request, raw_request)
            for record in raw_request.state.perf_metrics_records:
                self._perf_metrics_writer.submit(record)
        else:
            response = await self.openai_chat(chat_request, raw_request)
        if response is None:
            return "errored", {
                "type": "api_error",
                "message": "Internal server error"
            }

        status = getattr(response, "status_code", 500)
        if status != 200:
            try:
                payload = json.loads(response.body)
                message = payload.get("message") or json.dumps(payload)
            except (json.JSONDecodeError, AttributeError):
                message = "Internal server error"
            err_type = "invalid_request_error" if 400 <= status < 500 else "api_error"
            return "errored", {"type": err_type, "message": message}

        try:
            chat_response = ChatCompletionResponse(**json.loads(response.body))
            anthropic_response = convert_chat_response(
                chat_response,
                request_id=getattr(raw_request.state, "executor_client_id",
                                   None))
        except (AnthropicResponseError, ValidationError, json.JSONDecodeError):
            logger.error(
                "Invalid response from OpenAI chat pipeline in batch:\n"
                f"{traceback.format_exc()}")
            return "errored", {
                "type": "api_error",
                "message": "Internal server error"
            }
        return "succeeded", anthropic_response.model_dump(exclude_none=True)

    async def anthropic_create_batch(
            self, request: AnthropicCreateBatchRequest) -> Response:
        try:
            batch = self._batch_store().create(request.requests)
        except BatchStoreFullError as e:
            # 429, not 400: the request is valid and an identical one will
            # succeed later, so the client should back off rather than edit it.
            return anthropic_error_response(str(e), "rate_limit_error", 429)
        except ValueError as e:
            return anthropic_error_response(str(e), "invalid_request_error",
                                            400)
        return JSONResponse(content=batch.model_dump())

    async def anthropic_list_batches(
            self,
            # Validated here rather than clamped in the store: clamping turned
            # limit=0 into 1 instead of a 400, and bounded the page against the
            # retention limit, which is an unrelated quantity.
            limit: int = Query(20, ge=1, le=100),
            after_id: Optional[str] = None,
            before_id: Optional[str] = None) -> Response:
        try:
            batches, has_more = self._batch_store().list(limit=limit,
                                                         after_id=after_id,
                                                         before_id=before_id)
        except LookupError as e:
            # Saying so beats an empty page: an empty page is indistinguishable
            # from a finished walk, so the client stops early having silently
            # skipped every batch past the cursor.
            return anthropic_error_response(
                f"Unknown pagination cursor {e.args[0]!r}. The batch may have "
                "been deleted or expired; restart the listing without a cursor.",
                "invalid_request_error", 400)
        listing = AnthropicBatchList(
            data=batches,
            # Reported honestly rather than hardcoded false: a client that
            # asked for N and received N cannot otherwise tell a full page from
            # the end of the list, and silently stops early. It pages on with
            # ?after_id=<last_id>.
            has_more=has_more,
            first_id=batches[0].id if batches else None,
            last_id=batches[-1].id if batches else None,
        )
        return JSONResponse(content=listing.model_dump())

    async def anthropic_get_batch(self, batch_id: str) -> Response:
        batch = self._batch_store().get(batch_id)
        if batch is None:
            return self._no_such_batch(batch_id)
        return JSONResponse(content=batch.model_dump())

    async def anthropic_cancel_batch(self, batch_id: str) -> Response:
        batch = self._batch_store().cancel(batch_id)
        if batch is None:
            return self._no_such_batch(batch_id)
        return JSONResponse(content=batch.model_dump())

    async def anthropic_delete_batch(self, batch_id: str) -> Response:
        try:
            deleted = self._batch_store().delete(batch_id)
        except ValueError as e:
            return anthropic_error_response(str(e), "invalid_request_error",
                                            400)
        if not deleted:
            return self._no_such_batch(batch_id)
        return JSONResponse(content=AnthropicBatchDeleteResponse(
            id=batch_id).model_dump())

    async def anthropic_batch_results(self, batch_id: str) -> Response:
        store = self._batch_store()
        results = store.results(batch_id)
        if results is None:
            if not store.has(batch_id):
                return self._no_such_batch(batch_id)
            # Known batch, but not finished. 404 would say "no such batch",
            # which is wrong and would stop a client from polling.
            return anthropic_error_response(
                f"Message Batch {batch_id} is still processing; results are "
                "available once processing_status is 'ended'",
                "invalid_request_error", 400)
        return Response(content=results_to_jsonl(results),
                        media_type="application/x-ndjson")

    @staticmethod
    def _no_such_batch(batch_id: str) -> Response:
        # Batches are held in memory only, so an id from before a restart lands
        # here. Say so, rather than leaving the caller to wonder.
        return anthropic_error_response(
            f"Message Batch {batch_id} not found. Batches are stored in memory "
            "and do not survive a server restart.", "not_found_error", 404)

    async def openai_mm_encoder(self, request: ChatCompletionRequest,
                                raw_request: Request) -> Response:

        async def create_mm_embedding_response(promise: RequestOutput):
            await promise.aresult()
            # TODO: Replace mm_embedding_handles with a dedicated OpenAIBaseModel(JSON-safe), when enable multimodal disagg E2E
            params = promise.disaggregated_params
            mm_embedding_handles = (params.multimodal_embedding_handles
                                    if params else None)
            # The response returns only the embedding handles; release the
            # exports no caller can open.
            if params is not None:
                for handle in (params.mrope_position_ids_handle,
                               params.mrope_position_deltas_handle):
                    if handle is not None:
                        SharedTensorContainer.release_dict(handle)
            if not mm_embedding_handles:
                return self.create_error_response(
                    message="Multimodal embedding handle missing in response",
                    err_type="InternalServerError",
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR)
            if any("tensor_size" not in h for h in mm_embedding_handles):
                return self.create_error_response(
                    message="Multimodal embedding handle missing tensor_size",
                    err_type="InternalServerError",
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR)
            mm_embedding_handle = (mm_embedding_handles[0]
                                   if len(mm_embedding_handles) == 1 else
                                   mm_embedding_handles)
            num_tokens = sum(
                int(h["tensor_size"][0]) for h in mm_embedding_handles)
            return ChatCompletionResponse(
                id=str(promise.request_id),
                model=self.model,
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content="dummy"),
                        mm_embedding_handle=mm_embedding_handle,
                        finish_reason="length",
                    )
                ],
                usage=UsageInfo(
                    prompt_tokens=num_tokens,
                    completion_tokens=1,
                    total_tokens=num_tokens + 1,
                ),
            )

        input_started = _start_input_processing()
        try:
            ensure_request_chat_template_allowed(
                request, self.allow_request_chat_template)
            conversation: List[ConversationMessage] = []
            # Same pipeline as the chat route: the server template and the
            # model extension's tool serialization apply here too.
            render_resources = RenderResources.from_server(self)
            tool_dicts = None if request.tools is None else [
                render_resources.extension.serialize_tool(tool)
                for tool in request.tools
            ]

            try:
                conversation, mm_coroutines, mm_placeholder_counts, mm_item_order = parse_chat_messages_coroutines(
                    request.messages,
                    self.model_config,
                    self.multimodal_server_config,
                    request_media_io_kwargs=request.media_io_kwargs,
                    processor=self._media_processor,
                    mm_processor_kwargs=request.mm_processor_kwargs,
                )
            except ValidationError:
                # ValidatorIterator rejects extra fields; fall back to raw JSON.
                raw_body = await raw_request.json()
                raw_messages = raw_body.get("messages", [])
                conversation, mm_coroutines, mm_placeholder_counts, mm_item_order = parse_chat_messages_coroutines(
                    raw_messages,
                    self.model_config,
                    self.multimodal_server_config,
                    request_media_io_kwargs=request.media_io_kwargs,
                    processor=self._media_processor,
                    mm_processor_kwargs=request.mm_processor_kwargs,
                )

            mm_data = mm_embeddings = None
            if request.prompt_token_ids is not None:
                prompt = request.prompt_token_ids
            else:
                rendered, (
                    mm_data,
                    mm_embeddings) = await render_conversation_with_media(
                        render_resources,
                        mm_coroutines,
                        conversation=conversation,
                        mm_placeholder_counts=mm_placeholder_counts,
                        add_generation_prompt=request.add_generation_prompt,
                        tools=tool_dicts,
                        documents=request.documents,
                        chat_template=request.chat_template,
                        chat_template_kwargs=request.chat_template_kwargs,
                        injected_chat_template_kwargs=request.
                        injected_chat_template_kwargs,
                        prefer_native_ids=prefer_native_ids_for_chat(
                            conversation, render_resources.input_processor),
                    )
                prompt = (rendered.text
                          if rendered.text is not None else rendered.token_ids)
            prompt = prompt_inputs(prompt)

            if request.prompt_token_ids is not None:
                mm_data, mm_embeddings = await mm_coroutines
            if mm_embeddings:
                raise ValueError("Cannot use multimodal embeddings as input")
            if mm_data is not None:
                self._attach_multimodal_data(prompt, request, mm_data,
                                             mm_item_order)

            if request.mm_processor_kwargs:
                prompt["mm_processor_kwargs"] = request.mm_processor_kwargs

            promise = self.generator.generate_async(inputs=prompt, )
            _record_input_processing("total", input_started)
            input_started = None

            asyncio.create_task(self.await_disconnected(raw_request, promise))

            response = await create_mm_embedding_response(promise)
            await self._extract_metrics(promise, raw_request)
            return JSONResponse(content=response.model_dump())

        except CppExecutorError:
            logger.error(traceback.format_exc())
            # If internal executor error is raised, shutdown the server
            _record_generator_termination(self.generator)
            signal.raise_signal(signal.SIGINT)
        except Exception as e:
            logger.error(traceback.format_exc())
            return self._create_error_response_for_exception(e)
        finally:
            _record_input_processing("total", input_started)

    async def openai_completion(self, request: CompletionRequest,
                                raw_request: Request) -> Response:

        async def completion_response(
                promise: RequestOutput,
                postproc_params: Optional[PostprocParams]
        ) -> CompletionResponse:
            response = await promise
            if response.error is not None:
                raise RuntimeError(f"Generation failed: {response.error}")
            pp_result = self._postproc.apply(response, postproc_params)
            if disaggregated_params and disaggregated_params.request_type and disaggregated_params.request_type == "context_only":
                # Include prompt token ids for context-only requests
                pp_result.prompt_token_ids = response.prompt_token_ids
            if not is_context_only_disagg_params(disaggregated_params):
                pp_result = redact_response_opaque_state(pp_result)
            await self._extract_metrics(response, raw_request)
            return pp_result

        def merge_completion_responses(
                responses: List[CompletionResponse]) -> CompletionResponse:
            all_choices: List[CompletionResponseChoice] = []
            all_prompt_token_ids: List[List[int]] = []
            num_prompt_tokens = num_gen_tokens = num_cached_tokens = 0
            for rsp in responses:
                choices, usage = rsp.choices, rsp.usage
                all_choices.extend(choices)
                num_prompt_tokens += usage.prompt_tokens
                num_gen_tokens += usage.completion_tokens
                num_cached_tokens += usage.prompt_tokens_details.cached_tokens
                # Aggregate prompt token ids for context-only requests
                if rsp.prompt_token_ids is not None:
                    all_prompt_token_ids.append(rsp.prompt_token_ids)

            usage_info = UsageInfo(
                prompt_tokens=num_prompt_tokens,
                completion_tokens=num_gen_tokens,
                total_tokens=num_gen_tokens + num_prompt_tokens,
                prompt_tokens_details=PromptTokensDetails(
                    cached_tokens=num_cached_tokens, ),
            )
            merged_rsp = CompletionResponse(
                model=self.model,
                choices=all_choices,
                usage=usage_info,
                prompt_token_ids=all_prompt_token_ids,
            )
            return merged_rsp

        async def completion_generator(promise: RequestOutput,
                                       params: Optional[PostprocParams]):
            try:
                async for output in promise:
                    pp_result = self._postproc.apply(output, params)
                    for pp_res in pp_result:
                        yield pp_res
                await self._extract_metrics(output, raw_request)
            except Exception as e:
                logger.error(sanitize_opaque_state_text(traceback.format_exc()))
                # StreamingResponse commits HTTP 200 before the first
                # chunk, so we cannot change the status code.  Yield
                # an SSE error event so the stream terminates cleanly
                # instead of breaking the HTTP connection.
                error_data = json.dumps({
                    "error": {
                        "message": sanitize_opaque_state_text(str(e)),
                        "type": "server_error",
                        "code": None,
                        "param": None,
                    }
                })
                yield f"data: {error_data}\n\n"
                yield "data: [DONE]\n\n"

        async def merge_generators(generators: List[AsyncIterator[Any]]):
            result_queue = asyncio.Queue()
            finished = [False] * len(generators)

            async def producer(generator: AsyncIterator[Any], idx: int):
                async for output in generator:
                    await result_queue.put(output)
                finished[idx] = True

            tasks = [
                asyncio.create_task(producer(generator, idx))
                for idx, generator in enumerate(generators)
            ]

            while not all(finished) or not result_queue.empty():
                output = await result_queue.get()
                yield output
            await asyncio.gather(*tasks)

        async def generator_wrapper(generator: AsyncIterator[Any]):
            first_response = await anext(generator)
            raw_request.state.server_first_token_time = self._adjusted_steady_clock.now(
            )
            yield first_response
            async for output in generator:
                yield output
            yield "data: [DONE]\n\n"

        promises: list[RequestOutput] = []
        disconnect_tasks: list[asyncio.Task[None]] = []
        http_response: Response | None = None
        input_started = _start_input_processing()
        try:
            if isinstance(request.prompt, list) and not request.prompt:
                return self.create_error_response("'prompt' must not be empty.")
            if request.prompt is None or (request.prompt == "" and
                                          request.prompt_embeds is not None):
                # An empty prompt beside prompt_embeds is no prompt.
                prompts = []
            elif isinstance(request.prompt, str) or \
                (isinstance(request.prompt, list) and isinstance(request.prompt[0], int)):
                prompts = [request.prompt]
            else:
                prompts = request.prompt
            if request.prompt_embeds is not None:
                self._check_prompt_embeds_allowed(
                    to_llm_disaggregated_params(request.disaggregated_params))
                payloads = (request.prompt_embeds if isinstance(
                    request.prompt_embeds, list) else [request.prompt_embeds])
                embeds_prompts = await self._run_input_processor(
                    functools.partial(_prepare_completion_embeds, payloads,
                                      self._prompt_embeds_max_bytes,
                                      model_hidden_size(self.model_config)))
                prompts = embeds_prompts + list(prompts)
                embeds_prompts = None

            stream_response_id = None
            stream_created = None
            if request.stream and len(prompts) > 1:
                stream_response_id = f"cmpl-{uuid.uuid4().hex}"
                stream_created = int(time.time())

            postproc_params_collection: List[Optional[PostprocParams]] = []
            # Pass the model vocabulary size so ``logit_bias`` can be
            # expanded into an embedding bias tensor in the sampler.
            sampling_params = request.to_sampling_params(
                vocab_size=self._logit_bias_vocab_size(),
                gather_generation_logits=self.generator.args.
                gather_generation_logits,
                backend=self.generator.args.backend,
                external_engine=self._is_external_grpc_engine(),
                sampled_token_logprobs_only=self._one_model_spec_dec_enabled())
            add_thinking_budget_logits_processor(
                sampling_params,
                reasoning_parser=self.generator.args.reasoning_parser,
                tokenizer=self.tokenizer,
            )
            # TODO: better way to enable metrics
            if len(envs.TRTLLM_KVCACHE_TIME_OUTPUT_PATH) > 0:
                sampling_params.return_perf_metrics = True
            self._validate_internal_disagg_request(request, raw_request)
            disaggregated_params = to_llm_disaggregated_params(
                request.disaggregated_params)
            resolve_request_conversation_id(
                request, None if raw_request is None else raw_request.headers)
            conversation_params = to_llm_conversation_params(
                request.conversation_params)
            scheduling_params = self._get_scheduling_params(
                request, raw_request)
            for idx, prompt in enumerate(prompts):
                postproc_args = CompletionPostprocArgs.from_request(request)
                self._apply_spec_decode_stats_opt_in(postproc_args)
                postproc_args.prompt_idx = idx
                postproc_args.stream_response_id = stream_response_id
                postproc_args.stream_created = stream_created
                if request.echo:
                    postproc_args.prompt = prompt
                postproc_params = PostprocParams(
                    post_processor=completion_stream_post_processor
                    if request.stream else completion_response_post_processor,
                    postproc_args=postproc_args,
                )
                trace_headers = (None if raw_request is None else
                                 tracing.extract_trace_headers(
                                     raw_request.headers))

                prompt = prompt_inputs(prompt)
                if prompt.get("prompt") is not None:
                    prompt_token_ids, extra_processed_inputs = await self._run_input_processor(
                        functools.partial(self.generator.input_processor,
                                          prompt, sampling_params))
                    tokens_prompt = TokensPrompt(
                        prompt_token_ids=prompt_token_ids)
                else:
                    tokens_prompt = prompt
                if (postproc_args.echo
                        and sampling_params.prompt_logprobs is not None):
                    postproc_args.prompt_token_ids = list(
                        tokens_prompt["prompt_token_ids"])

                promise = self.generator.generate_async(
                    inputs=tokens_prompt,
                    sampling_params=sampling_params,
                    _postproc_params=postproc_params,
                    streaming=request.stream,
                    lora_request=request.lora_request,
                    disaggregated_params=disaggregated_params,
                    conversation_params=conversation_params,
                    scheduling_params=scheduling_params,
                    trace_headers=trace_headers,
                    kv_hints=request.kv_hints,
                    **self._priority_kwargs(request))
                promises.append(promise)
                disconnect_tasks.append(
                    asyncio.create_task(
                        self.await_disconnected(raw_request, promise)))
                if not self.postproc_worker_enabled:
                    postproc_args.tokenizer = self.tokenizer
                    postproc_args.num_prompt_tokens = len(
                        promise.prompt_token_ids)
                postproc_params_collection.append(
                    None if self.postproc_worker_enabled else postproc_params)

            _record_input_processing("total", input_started)
            input_started = None
            # The engine keeps only the identity of prompt_embeds rows it was given.
            prompts = prompt = tokens_prompt = None

            if request.stream:
                generators = [
                    completion_generator(promise, params) for promise, params in
                    zip(promises, postproc_params_collection)
                ]
                response_generator = merge_generators(generators) if len(
                    promises) > 1 else generators[0]
                http_response = StreamingResponse(
                    content=generator_wrapper(response_generator),
                    media_type="text/event-stream")
            else:
                rsps = await asyncio.gather(*[
                    completion_response(promise, params) for promise, params in
                    zip(promises, postproc_params_collection)
                ])
                response = merge_completion_responses(rsps) if len(
                    rsps) > 1 else rsps[0]
                http_response = JSONResponse(content=response.model_dump())
            return http_response
        except CppExecutorError:
            logger.error(traceback.format_exc())
            # If internal executor error is raised, shutdown the server
            _record_generator_termination(self.generator)
            signal.raise_signal(signal.SIGINT)
        except Exception as e:
            logger.error(sanitize_opaque_state_text(traceback.format_exc()))
            return self._create_error_response_for_exception(e)
        finally:
            # A later prompt can fail or be cancelled while earlier requests
            # are running. Keep them alive only once the response is ready.
            if http_response is None:
                for task in disconnect_tasks:
                    task.cancel()
                for promise in promises:
                    try:
                        promise.abort()
                    except Exception as exc:
                        logger.warning("Failed to abort completion: %s", exc)
            _record_input_processing("total", input_started)

    async def chat_harmony(self, request: ChatCompletionRequest,
                           raw_request: Request) -> Response:
        """Chat Completion API with harmony format support.

        Supports both streaming and non-streaming modes.
        """

        async def create_streaming_generator(promise: RequestOutput,
                                             postproc_params: PostprocParams):
            try:
                first_response = await anext(promise)
                raw_request.state.server_first_token_time = (
                    self._adjusted_steady_clock.now())
                pp_results = self._postproc.apply(first_response,
                                                  postproc_params)
                for pp_res in pp_results:
                    yield pp_res
                res = first_response
                async for res in promise:
                    pp_results = self._postproc.apply(res, postproc_params)
                    for pp_res in pp_results:
                        yield pp_res
                yield "data: [DONE]\n\n"
                await self._extract_metrics(res, raw_request)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.error(sanitize_opaque_state_text(traceback.format_exc()))
                raise

        input_started = _start_input_processing()
        try:
            if has_prompt_embeds_parts(
                    request.messages) or await raw_body_has_prompt_embeds(
                        raw_request):
                # Harmony renders messages itself and would drop the part.
                return self.create_error_response(
                    "prompt_embeds parts are not supported for harmony models.")
            ensure_request_chat_template_allowed(
                request, self.allow_request_chat_template)
            # Named tool_choice (forced function call) is not yet supported on
            # the harmony / GPT-OSS path; return a clear 4xx pointing to the
            # follow-up sub-task rather than silently falling back to "auto".
            # See TRTLLM-12758 (and its harmony follow-up).
            if isinstance(request.tool_choice,
                          ChatCompletionNamedToolChoiceParam):
                return self.create_error_response(
                    message=("tool_choice with a named function is not yet "
                             "supported for harmony / GPT-OSS models. Tracking "
                             "follow-up: harmony sub-task of TRTLLM-12758."),
                    err_type="BadRequestError",
                    status_code=HTTPStatus.BAD_REQUEST)
            if request.tool_choice == "required":
                # The harmony path treats unknown tool_choice values like
                # "auto"; reject instead of silently degrading.
                raise ValueError(
                    "tool_choice='required' is not supported for this model.")
            # Initialize HarmonyAdapter
            # NOTE: WAR for Disagg failure, may affect perf if no warmup
            if not self.harmony_adapter:
                self.harmony_adapter = get_harmony_adapter()

            # Reuse pre-tokenized harmony tokens when forwarded by an upstream
            # context worker (disaggregated serving). Otherwise, run the
            # Harmony adapter on the request messages.
            try:
                harmony_tokens = tokenize_harmony_chat_request(
                    request, harmony_adapter=self.harmony_adapter)
            except Exception:
                logger.error("messages_dict: %s", request.messages)
                logger.error("tools: %s", request.tools)
                logger.error("request: %s", request)
                raise

            # Get harmony stop tokens
            harmony_stop_tokens = self.harmony_adapter.get_stop_tokens()
            if request.stop_token_ids:
                request.stop_token_ids.extend(harmony_stop_tokens)
            else:
                request.stop_token_ids = harmony_stop_tokens

            sampling_params = request.to_sampling_params(
                vocab_size=self._logit_bias_vocab_size(),
                reasoning_parser="gpt_oss")
            if sampling_params.thinking_token_budget is not None:
                raise ValueError(
                    "thinking_token_budget is not supported by the Harmony "
                    "GPT-OSS serving path; use reasoning_effort instead")
            sampling_params.detokenize = False  # Harmony adapter handles detokenization
            # The server-level effective flag already enables engine metrics
            # for header or JSONL output.
            if len(envs.TRTLLM_KVCACHE_TIME_OUTPUT_PATH) > 0:
                sampling_params.return_perf_metrics = True
            self._validate_internal_disagg_request(request, raw_request)
            disaggregated_params = to_llm_disaggregated_params(
                request.disaggregated_params)
            trace_headers = (None if raw_request is None else
                             tracing.extract_trace_headers(raw_request.headers))

            postproc_args = ChatCompletionPostprocArgs.from_request(request)
            # No spec-decode opt-in here on purpose. The Harmony handlers build
            # their choices in harmony_adapter, which carries no per-request
            # spec-decode data at all -- avg_decoded_tokens_per_iter is absent
            # from that path too -- so setting the flag would configure
            # something nothing reads. Extending Harmony should cover both
            # fields together; handle_non_streaming_response would need the
            # GenerationResult threaded through, as it currently receives only
            # the outputs.
            postproc_params = PostprocParams(
                post_processor=chat_harmony_streaming_post_processor
                if request.stream else chat_harmony_post_processor,
                postproc_args=postproc_args,
            )

            resolve_request_conversation_id(
                request, None if raw_request is None else raw_request.headers)
            conversation_params = to_llm_conversation_params(
                request.conversation_params)
            scheduling_params = self._get_scheduling_params(
                request, raw_request)

            # Generate
            promise = self.generator.generate_async(
                inputs=harmony_tokens,
                sampling_params=sampling_params,
                _postproc_params=postproc_params
                if self.postproc_worker_enabled else None,
                streaming=bool(request.stream),
                lora_request=request.lora_request,
                scheduling_params=scheduling_params,
                disaggregated_params=disaggregated_params,
                conversation_params=conversation_params,
                trace_headers=trace_headers,
                kv_hints=request.kv_hints,
                **self._priority_kwargs(request),
            )
            _record_input_processing("total", input_started)
            input_started = None

            if not self.postproc_worker_enabled:
                postproc_args.num_prompt_tokens = _prompt_token_count(promise)

            # Disconnect cancellation
            asyncio.create_task(self.await_disconnected(raw_request, promise))

            # Handle streaming
            if request.stream:
                return StreamingResponse(content=create_streaming_generator(
                    promise, postproc_params),
                                         media_type="text/event-stream")
            else:
                response = await self._create_chat_response(
                    promise, postproc_params, raw_request, disaggregated_params)
                return JSONResponse(response.model_dump())

        except ValueError as e:
            return self._create_error_response_for_exception(e)
        except Exception as e:
            logger.error("Error in harmony chat completion: %s",
                         sanitize_opaque_state_text(str(e)))
            logger.debug("Error details: %s",
                         sanitize_opaque_state_text(traceback.format_exc()))
            return self._create_error_response_for_exception(
                e, default_err_type="internal_error")
        finally:
            _record_input_processing("total", input_started)

    def _responses_prompt_tokens_excluded_from_usage(
            self, request: ResponsesRequest) -> int:
        """Trailing rendered prompt tokens the usage of ``request`` leaves out.

        Off the Harmony path this route renders its input as the chat route
        renders a request with a generation prompt and no request-level
        template, and asks the same question about it, so both routes report
        the same prompt usage for the same prompt (kimi_k3 leaves out its
        generation channel opener).
        """
        if self.use_harmony:
            return 0
        # A generation-only handoff runs the prompt the context worker relayed
        # instead of rendering one; asked as the render path asks it.
        relayed = request.relayed_prompt_token_ids() is not None
        render_resources = RenderResources.from_server(self)
        return render_resources.prompt_tokens_excluded_from_usage(
            add_generation_prompt=True,
            pre_tokenized=relayed,
            request_chat_template=None,
        )

    async def openai_responses(self, request: ResponsesRequest,
                               raw_request: Request) -> Response:
        """Serve one /v1/responses request, streaming or not.

        ``parallel_tool_calls=false`` ends generation after the first tool
        call where the tool-call format has a text that ends one call
        (``BaseToolParser.single_call_stops``); elsewhere, and on the Harmony
        path, it is accepted but not enforced (logged once). So are, on the
        non-Harmony path, ``tool_choice`` values other than "auto" and
        "none". ``tool_choice="none"`` skips tool parsing.
        """

        async def create_response(
                promise: RequestOutput,
                postproc_params: PostprocParams) -> ResponsesResponse:
            await promise.aresult()
            args = postproc_params.postproc_args
            response = await self._postproc.apply_async(
                promise,
                lambda: responses_api_create_response(
                    generator=promise,
                    request=request,
                    sampling_params=args.sampling_params,
                    model_name=self.model,
                    conversation_store=self.conversation_store,
                    generation_result=None,
                    # request.store is applied downstream.
                    enable_store=self.enable_store,
                    use_harmony=self.use_harmony,
                    reasoning_parser=args.reasoning_parser,
                    tool_parser=args.tool_parser,
                    num_prompt_tokens=args.usage_num_prompt_tokens(),
                    tokenizer=self.tokenizer,
                ))
            # A postprocessing worker's result has no prompt token ids, and the
            # context-only handoff needs them, so take them from the promise as
            # the chat path does.
            if (request.disaggregated_params is not None
                    and request.disaggregated_params.request_type
                    == "context_only"):
                response.prompt_token_ids = promise.prompt_token_ids
            if not is_context_only_disagg_params(request.disaggregated_params):
                response = redact_response_opaque_state(response)

            await self._extract_metrics(promise, raw_request)
            return response

        async def create_streaming_generator(promise: RequestOutput,
                                             postproc_params: PostprocParams):
            args = postproc_params.postproc_args
            streaming_processor = args.streaming_processor
            initial_responses = streaming_processor.get_initial_responses()
            for initial_response in initial_responses:
                yield initial_response

            # The promise yields itself as each result, so a promise that is
            # already finished is its own first and last result and the
            # stream ends with that result's terminal event.
            first_response = await anext(promise, promise)
            raw_request.state.server_first_token_time = (
                self._adjusted_steady_clock.now())
            pp_results = self._postproc.apply(first_response, postproc_params)
            for pp_res in pp_results:
                yield pp_res
            # The loop below binds nothing when there is only one result.
            res = first_response
            async for res in promise:
                pp_results = self._postproc.apply(res, postproc_params)
                for pp_res in pp_results:
                    yield pp_res
            await self._extract_metrics(res, raw_request)

        input_started = _start_input_processing()
        try:
            if request.background:
                logger.warning(
                    "Request.background is not supported yet, will fallback to foreground processing."
                )

            # Reject rather than silently ignore: with storage disabled
            # (TRTLLM_RESPONSES_API_DISABLE_STORE, postproc workers, or
            # multi-frontend serving) the previous response can never be
            # resolved.
            if request.previous_response_id is not None and not self.enable_store:
                return self.create_error_response(
                    err_type="InvalidRequestError",
                    message=("'previous_response_id' requires response "
                             "storage, which is disabled on this server."),
                )

            # A web_search server tool this server cannot honour gets a 400
            # only under TRTLLM_WEB_SEARCH_UNAVAILABLE=reject, for clients that
            # drop the tool and retry rather than take an answer that may look
            # searched. By default the request is served without the tool (see
            # web_search_rejection_reason).
            web_search_error = web_search_rejection_reason(request.tools)
            if web_search_error is not None:
                return self.create_error_response(
                    err_type="InvalidRequestError",
                    message=(f"'web_search' cannot be honoured: "
                             f"{web_search_error}."),
                )

            # The signature check comes before anything is rendered or stored:
            # encoded_opaque_state and ctx_info_endpoint name a peer this
            # worker would pull KV cache from.
            self._validate_internal_disagg_request(request, raw_request)

            # parallel_tool_calls=false ends generation after the first tool
            # call where the tool-call format allows it (applied below, once
            # the sampling params exist); elsewhere it is accepted and said
            # once.
            single_call_stops: tuple[str, ...] = ()
            if ("parallel_tool_calls" in request.model_fields_set
                    and request.parallel_tool_calls is False):
                if not self.use_harmony:
                    single_call_stops = _single_tool_call_stops(
                        self.tool_parser)
                if not single_call_stops:
                    logger.warning_once(
                        "Responses API: 'parallel_tool_calls=false' is "
                        "accepted but not enforced for this tool-call format; "
                        "the model may still emit several tool calls in one "
                        "turn.",
                        key="responses_parallel_tool_calls_unenforced")
            if not self.use_harmony and request.tool_choice not in ("auto",
                                                                    "none"):
                logger.warning_once(
                    "Responses API: 'tool_choice' values other than 'auto' "
                    "and 'none' are accepted but not enforced on this model "
                    "path; generation is not constrained by them.",
                    key="responses_tool_choice_unenforced")

            # Get prev response
            prev_response = None
            if self.enable_store:
                prev_response_id = request.previous_response_id
                if prev_response_id is not None:
                    if not prev_response_id.startswith("resp_"):
                        return self._create_invalid_response_id_error(
                            prev_response_id)

                    prev_response = await self.conversation_store.load_response(
                        prev_response_id)
                    if prev_response is None:
                        logger.debug(
                            f"response_id {prev_response_id} not found")
                        return self._create_response_id_not_found_error(
                            prev_response_id)

            if self._is_external_grpc_engine():
                if request.thinking_token_budget is not None:
                    return self.create_error_response(
                        message=(
                            "thinking_token_budget is not supported on this "
                            "engine gRPC client"),
                        err_type="BadRequestError",
                        status_code=HTTPStatus.BAD_REQUEST,
                    )
                if request.top_logprobs is not None and request.top_logprobs > 0:
                    return self.create_error_response(
                        message=("top_logprobs > 0 is not supported by "
                                 "/v1/responses on this engine gRPC client"),
                        err_type="BadRequestError",
                        status_code=HTTPStatus.BAD_REQUEST,
                    )
                if request.kv_hints is not None:
                    return self.create_error_response(
                        message=(
                            "kv_hints is not supported on this engine gRPC "
                            "client"),
                        err_type="BadRequestError",
                        status_code=HTTPStatus.BAD_REQUEST,
                    )
                if request.disaggregated_params is not None:
                    return self.create_error_response(
                        message=("disaggregated_params is not supported on the "
                                 "aggregated engine gRPC client"),
                        err_type="BadRequestError",
                        status_code=HTTPStatus.BAD_REQUEST,
                    )

            input_tokens, sampling_params = await responses_api_request_preprocess(
                request=request,
                prev_response=prev_response,
                conversation_store=self.conversation_store,
                # Not folded with request.store: prior context is still read
                # for a store=false follow-up; persisting checks request.store.
                enable_store=self.enable_store,
                use_harmony=self.use_harmony,
                tokenizer=self.tokenizer if not self.use_harmony else None,
                model_config=self.model_config
                if not self.use_harmony else None,
                processor=self.processor if not self.use_harmony else None,
                media_processor=self._media_processor
                if not self.use_harmony else None,
                reasoning_parser=self.generator.args.reasoning_parser
                if not self.use_harmony else "gpt_oss",
                multimodal_server_config=self.multimodal_server_config,
                chat_template=self.chat_template
                if not self.use_harmony else None,
                input_processor=getattr(self.generator, "input_processor", None)
                if not self.use_harmony else None,
            )
            if not self.use_harmony:
                # Detokenize as chat completions does for these parsers: a
                # parser that reads special tokens needs them kept, and Kimi-K3's
                # tags also need them without spaces in between. Without this,
                # `<|open|>tools<|sep|>` arrives as `<|open|> tools <|sep|>` and
                # every K3 tool call reaches the client as message text.
                sampling_params._omit_chat_eos = RenderResources.from_server(
                    self).extension.omit_chat_eos
                _configure_parser_special_token_decoding(
                    sampling_params,
                    reasoning_parser_name=self.generator.args.reasoning_parser,
                    tool_parser_name=self.tool_parser,
                    has_tools=bool(request.tools))
            if (single_call_stops and request.tools
                    and request.tool_choice != "none"):
                # A Responses request sets no stops of its own, so these
                # always apply.
                _stop_after_first_tool_call(sampling_params, single_call_stops)

            streaming_processor = None
            if request.stream:
                # Per-request streaming processor
                streaming_processor = ResponsesStreamingProcessor(
                    request=request,
                    sampling_params=sampling_params,
                    model_name=self.model,
                    conversation_store=self.conversation_store,
                    enable_store=self.enable_store,
                    use_harmony=self.use_harmony,
                    reasoning_parser=self.generator.args.reasoning_parser,
                    tool_parser=self.tool_parser,
                )

            postproc_args = ResponsesAPIPostprocArgs(
                model=self.model,
                request=request,
                sampling_params=sampling_params,
                use_harmony=self.use_harmony,
                reasoning_parser=self.generator.args.reasoning_parser,
                tool_parser=self.tool_parser,
                streaming_processor=streaming_processor,
            )
            postproc_args.num_prompt_tokens_offset = (
                self._responses_prompt_tokens_excluded_from_usage(request))
            postproc_params = PostprocParams(
                post_processor=responses_api_streaming_post_processor
                if request.stream else responses_api_post_processor,
                postproc_args=postproc_args,
            )
            disaggregated_params = to_llm_disaggregated_params(
                request.disaggregated_params)
            conversation_params = to_llm_conversation_params(
                request.conversation_params)
            promise = self.generator.generate_async(
                inputs=input_tokens,
                sampling_params=sampling_params,
                streaming=request.stream,
                disaggregated_params=disaggregated_params,
                conversation_params=conversation_params,
                kv_hints=request.kv_hints,
                _postproc_params=postproc_params
                if self.postproc_worker_enabled else None,
            )
            _record_input_processing("total", input_started)
            input_started = None

            if not self.postproc_worker_enabled:
                # Set by the executor only for postprocessing it runs itself.
                postproc_args.num_prompt_tokens = _prompt_token_count(promise)
                postproc_args.tokenizer = self.tokenizer

            if self.postproc_worker_enabled and request.store:
                logger.warning(
                    "Postproc workers are enabled, request will not be stored!")

            asyncio.create_task(self.await_disconnected(raw_request, promise))

            if request.stream:
                return ClosingStreamingResponse(
                    content=keep_responses_stream_alive(
                        guard_responses_stream(
                            create_streaming_generator(promise,
                                                       postproc_params),
                            streaming_processor.get_stream_failed_events,
                        )),
                    media_type="text/event-stream")
            else:
                response = await create_response(promise, postproc_params)
                # Context-only: the orchestrator may ask for the prompt as a
                # base64 int32 buffer, as on the chat path.
                if (request.disaggregated_params is not None and
                        request.disaggregated_params.return_prompt_token_ids_b64
                        and response.prompt_token_ids is not None):
                    import numpy as np
                    response.prompt_token_ids_b64 = base64.b64encode(
                        np.asarray(response.prompt_token_ids,
                                   dtype=np.int32).tobytes()).decode("ascii")
                    response.prompt_token_ids = None
                # by_alias: e.g. text.format.schema goes out under its wire name.
                return JSONResponse(content=response.model_dump(by_alias=True))
        except CppExecutorError:
            logger.error(traceback.format_exc())
            # If internal executor error is raised, shutdown the server
            _record_generator_termination(self.generator)
            signal.raise_signal(signal.SIGINT)
        except Exception as e:
            logger.error(sanitize_opaque_state_text(traceback.format_exc()))
            return self._create_error_response_for_exception(e)

        finally:
            _record_input_processing("total", input_started)

        return JSONResponse(content={"detail": "None"})

    async def openai_responses_get_response(self,
                                            response_id: str) -> JSONResponse:
        logger.info(f"Getting response: {response_id}")
        if not self.enable_store:
            return self.create_error_response(
                message="Response storage is disabled",
                err_type="InvalidRequestError")

        if not response_id.startswith("resp_"):
            return self._create_invalid_response_id_error(response_id)

        response = await self.conversation_store.load_response(response_id)
        if response is None:
            return self._create_response_id_not_found_error(response_id)

        response = redact_response_opaque_state(response)
        return JSONResponse(content=response.model_dump(by_alias=True))

    async def openai_responses_delete_response(
            self, response_id: str) -> JSONResponse:
        logger.info(f"Deleting response: {response_id}")
        if not self.enable_store:
            return self.create_error_response(
                message="Response storage is disabled",
                err_type="InvalidRequestError")

        if not response_id.startswith("resp_"):
            return self._create_invalid_response_id_error(response_id)

        success = await self.conversation_store.pop_response(response_id)
        if not success:
            return self._create_response_id_not_found_error(response_id)

        return JSONResponse(content={
            "id": response_id,
            "object": "response",
            "deleted": True
        })

    async def tokenize(self, request: TokenizeRequest) -> JSONResponse:
        try:
            token_ids = self.tokenizer.encode(request.prompt)
            response = TokenizeResponse(count=len(token_ids), tokens=token_ids)
            return JSONResponse(content=response.model_dump())
        except Exception as e:
            return self.create_error_response(
                message=str(e),
                err_type="InvalidRequestError",
                status_code=HTTPStatus.BAD_REQUEST)

    async def start_profile(
            self,
            request: Optional[StartProfileRequest] = None) -> JSONResponse:
        """Start runtime profiling in the backend engine.

        See ``StartProfileRequest`` for the optional profiling settings.

        The backend ``PyExecutor.start_profile`` schedules the profile
        window and the broadcasted ``PROFILE_START_REQUEST_ID`` queue
        item wakes the executor loop, so no tickle-via-generation is
        needed on this side — the captured chrome trace stays free of
        synthetic single-token forward passes.

        The underlying ``GenerationExecutor.start_profile`` call may
        block (it waits for the worker subprocess to ack on the
        IPC-proxy path, up to ~60s). We run it on a worker thread via
        ``asyncio.to_thread`` so the FastAPI event loop stays
        responsive to other endpoints during that wait.
        """
        if request is None:
            request = StartProfileRequest()

        def _start_profile(profile_request: StartProfileRequest) -> None:
            start_profile = getattr(self.generator, "start_profile", None)
            if start_profile is None:
                raise RuntimeError(
                    "start_profile is not supported on this generator.")
            output_dir = profile_request.output_dir
            if output_dir is not None and not getattr(
                    self, "_runtime_control_api_key", None):
                output_dir = _resolve_unsigned_profile_output_dir(output_dir)
            start_profile(
                output_dir=output_dir,
                num_steps=profile_request.num_steps,
                start_step=profile_request.start_step,
                activities=profile_request.activities,
                with_stack=profile_request.with_stack,
                record_shapes=profile_request.record_shapes,
                profile_memory=profile_request.profile_memory,
                profile_prefix=profile_request.profile_prefix,
            )

        try:
            await asyncio.to_thread(_start_profile, request)
        except NotImplementedError as e:
            return self._create_not_supported_error(str(e))
        except (RuntimeError, OSError, ValueError, RPCError, TimeoutError) as e:
            error = e.cause if isinstance(
                e, RPCError) and e.cause is not None else e
            msg = str(error)
            if isinstance(error, ValueError):
                status = HTTPStatus.BAD_REQUEST
            elif isinstance(error, RuntimeError) and (
                    msg == PROFILE_ALREADY_IN_PROGRESS
                    or msg.startswith(f"{PROFILE_ALREADY_IN_PROGRESS} (")):
                status = HTTPStatus.CONFLICT
            elif isinstance(
                    error,
                    RuntimeError) and msg.startswith(PROFILE_START_TIMEOUT):
                status = HTTPStatus.GATEWAY_TIMEOUT
            else:
                status = HTTPStatus.INTERNAL_SERVER_ERROR

            if status in (HTTPStatus.INTERNAL_SERVER_ERROR,
                          HTTPStatus.GATEWAY_TIMEOUT):
                logger.error(f"/start_profile failed: {e}")
            else:
                logger.info(f"/start_profile rejected: {e}")
            return JSONResponse(content={
                "success": False,
                "message": msg
            },
                                status_code=status)

        return JSONResponse(content={"message": "Profiling started"})

    async def stop_profile(self) -> JSONResponse:
        """Stop any in-progress runtime profiling and flush traces.

        The backend ``PyExecutor.stop_profile`` schedules the stop and
        the broadcasted ``PROFILE_STOP_REQUEST_ID`` queue item wakes the
        executor loop. The call blocks until ``profile_step()`` has
        actually fired the stop, so by the time this handler returns 200
        the chrome trace is on disk. No synthetic ``generate_async([0])``
        tickle is submitted, so the captured trace is free of HTTP-layer
        events.

        The wait can take up to ~35s on the IPC-proxy path. We run the
        blocking call on a worker thread via ``asyncio.to_thread`` so
        the FastAPI event loop stays responsive to other endpoints
        (notably ``/health`` for liveness checks) during the flush.
        """
        try:
            await asyncio.to_thread(self.generator.stop_profile)
        except NotImplementedError as e:
            return self._create_not_supported_error(str(e))
        except (RuntimeError, OSError, ValueError, RPCError, TimeoutError) as e:
            logger.error(f"/stop_profile failed: {e}")
            error = e.cause if isinstance(
                e, RPCError) and e.cause is not None else e
            msg = str(error)
            if isinstance(error, ValueError):
                status = HTTPStatus.BAD_REQUEST
            elif isinstance(
                    error,
                    RuntimeError) and msg.startswith(PROFILE_STOP_TIMEOUT):
                status = HTTPStatus.GATEWAY_TIMEOUT
            else:
                status = HTTPStatus.INTERNAL_SERVER_ERROR
            return JSONResponse(content={"error": msg}, status_code=status)

        return JSONResponse(content={"message": "Profiling stopped"})

    @staticmethod
    def _runtime_control_error_response(error: Exception) -> JSONResponse:
        if isinstance(error, ValueError):
            status_code = HTTPStatus.BAD_REQUEST
        elif (isinstance(error, RuntimeError) and
              ("already parked" in str(error) or "while state is" in str(error)
               or "admission transition" in str(error))):
            status_code = HTTPStatus.CONFLICT
        else:
            status_code = HTTPStatus.INTERNAL_SERVER_ERROR
        return JSONResponse(status_code=status_code,
                            content={"error": {
                                "message": str(error)
                            }})

    async def _call_runtime_memory_method(self, method: str, *args:
                                          object) -> object:
        operation = getattr(self.generator, method)
        if isinstance(self.generator, AsyncLLM):
            return await operation(*args)
        return await asyncio.to_thread(operation, *args)

    async def runtime_release_memory(
        self,
        request: Optional[RuntimeMemoryUpdateRequest] = None,
    ) -> JSONResponse:
        try:
            if request is not None and request.tags == []:
                raise ValueError("Runtime memory tags must not be empty.")
            tags = None if request is None else request.tags
            await self._call_runtime_memory_method("release", tags)
        except Exception as error:
            return self._runtime_control_error_response(error)
        return JSONResponse(content={"status": "success"})

    async def runtime_resume_memory(
        self,
        request: Optional[RuntimeMemoryUpdateRequest] = None,
    ) -> JSONResponse:
        try:
            if request is not None and request.tags == []:
                raise ValueError("Runtime memory tags must not be empty.")
            tags = None if request is None else request.tags
            await self._call_runtime_memory_method("resume", tags)
        except Exception as error:
            return self._runtime_control_error_response(error)
        return JSONResponse(content={"status": "success"})

    async def runtime_memory_status(self) -> JSONResponse:
        try:
            status = await self._call_runtime_memory_method("get_memory_status")
        except Exception as error:
            return JSONResponse(status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                                content={"error": {
                                    "message": str(error)
                                }})
        return JSONResponse(content=status.model_dump(mode="json"))

    async def memory_report(self) -> JSONResponse:
        """Where each GPU worker's memory is going, as JSON records.

        See ``LLM.get_memory_report``. Concurrent requests share one
        in-flight gather rather than each asking every rank again.
        """
        task = self._memory_report_task
        if task is None or task.done():
            task = asyncio.ensure_future(
                self._call_runtime_memory_method("get_memory_report"))
            self._memory_report_task = task
        try:
            # Shielded: a client that disconnects must not cancel the
            # gather other requests are waiting on.
            reports = await asyncio.shield(task)
        except NotImplementedError as error:
            return self._create_not_supported_error(str(error))
        except Exception as error:
            return JSONResponse(status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                                content={"error": {
                                    "message": str(error)
                                }})
        return JSONResponse(content={"reports": reports})

    async def release_memory(self,
                             request: MemoryUpdateRequest) -> JSONResponse:
        assert isinstance(
            self.generator, AsyncLLM
        ), "/release_memory endpoint is only supported with AsyncLLM()"
        try:
            await self.generator.release(request.tags)
        except Exception as error:
            return self._runtime_control_error_response(error)
        return JSONResponse(content={"status": "success"})

    async def resume_memory(self, request: MemoryUpdateRequest) -> JSONResponse:
        assert isinstance(
            self.generator, AsyncLLM
        ), "/resume_memory endpoint is only supported with AsyncLLM()"
        try:
            await self.generator.resume(request.tags)
        except Exception as error:
            return self._runtime_control_error_response(error)
        return JSONResponse(content={"status": "success"})

    async def update_weights(self,
                             request: UpdateWeightsRequest) -> JSONResponse:
        assert isinstance(
            self.generator, AsyncLLM
        ), "/update_weights endpoint is only supported with AsyncLLM()"
        await self.generator.collective_rpc('update_weights',
                                            args=(request.weights, ))
        return JSONResponse(content={"status": "success"})

    async def _live_tokens_per_block(self) -> Optional[int]:
        """Return the runtime's effective KV block size, or None if unknown.

        The executor layer already turns RPC failures into an empty dict, so
        the only failure left to absorb here is ``encode_only``, which rejects
        the call outright. Generators without a KV cache (VisualGen) have no
        such method. Both mean "fall back to the configured value".
        """
        get_capacity = getattr(self.generator, "get_kv_cache_capacity", None)
        if get_capacity is None:
            return None
        try:
            # Off-loop: the RPC blocks, and this worker's own heartbeat task
            # shares this loop, so stalling it here can lapse its registration.
            capacity = await asyncio.to_thread(get_capacity)
        except RuntimeError as e:
            logger.debug(f"Could not read live tokens_per_block: {e}")
            return None
        return capacity.get("tokensPerBlock") or None

    async def _get_server_info_http(self, raw_request: Request) -> JSONResponse:
        """Serve ordinary metadata or answer the caller's authenticated challenge."""
        return await self.get_server_info(raw_request)

    async def get_server_info(self,
                              raw_request: Optional[Request] = None
                              ) -> JSONResponse:
        challenge = None
        if raw_request is not None and CONTEXT_PROBE_HEADER in raw_request.headers:
            try:
                challenge = validate_context_probe(
                    self._internal_disagg_auth_key, raw_request.headers)
            except ValueError as error:
                raise HTTPException(status_code=403,
                                    detail=str(error)) from error
        # Note: calling self.generator.disaggregated_params and startup_metrics below
        # may trigger an RPC sync call, blocking the server event loop. Since this server_info
        # is usually called only once before accepting requests, it's not a big concern.
        content = {"disaggregated_params": self.generator.disaggregated_params}
        executor = getattr(self.generator, "_executor", None)
        capability = getattr(executor, "supports_logical_context_cancellation",
                             None)
        content["supports_logical_context_cancellation"] = False
        if (self._accepts_context_controls() and callable(capability)
                and callable(
                    getattr(executor, "reserve_context_cancellation", None))
                and callable(
                    getattr(executor, "cancel_context_cancellation", None))):
            try:
                content["supports_logical_context_cancellation"] = (
                    await asyncio.to_thread(capability) is True)
            except RPCError:
                # Unavailable is retryable; only a completed probe can reject support.
                content["supports_logical_context_cancellation"] = None
                logger.warning("Context cancellation capability is unavailable")
        # A router or caller checks this before trusting prompt token ids that
        # another process rendered; it is computed once, then reused.
        render_fingerprint = getattr(self, "_render_fingerprint", None)
        if render_fingerprint is None:
            try:
                # Hashing the vocabulary takes a moment; keep the event loop free.
                render_fingerprint = await asyncio.to_thread(
                    lambda: RenderResources.from_server(self).fingerprint())
                self._render_fingerprint = render_fingerprint
            except Exception:
                logger.warning("Could not compute the rendering fingerprint:\n"
                               f"{traceback.format_exc()}")
        if render_fingerprint is not None:
            content["render_fingerprint"] = render_fingerprint
        args = getattr(self.generator, "args", None)
        if args is not None:
            if args.max_batch_size is not None:
                content["max_batch_size"] = args.max_batch_size
            # A pooled generation router bounds the seat wait by it; null (no
            # timeout) is reported too, so the router can tell it from unset.
            cache_transceiver_config = getattr(args, "cache_transceiver_config",
                                               None)
            if cache_transceiver_config is not None:
                content[
                    "kv_transfer_timeout_ms"] = cache_transceiver_config.kv_transfer_timeout_ms
            kv_cache_config = args.kv_cache_config
            if kv_cache_config is not None:
                content[
                    "kv_cache_hash_algo"] = get_effective_kv_cache_event_hash_algo(
                        kv_cache_config.kv_cache_event_hash_algo,
                        kv_cache_config.use_kv_cache_manager_v2)
                if kv_cache_config.tokens_per_block is not None:
                    content[
                        "tokens_per_block"] = kv_cache_config.tokens_per_block
            # The runtime may override the configured block size (e.g. FlashMLA
            # forces 64) in the worker process, so args.kv_cache_config still
            # holds the pre-override value here. A kv-cache-aware router hashes
            # prompts in whatever block size this endpoint publishes, so a
            # stale value makes every block hash miss. Prefer the live value.
            live_tokens_per_block = await self._live_tokens_per_block()
            if live_tokens_per_block is not None:
                content["tokens_per_block"] = live_tokens_per_block
        content["startup_metrics"] = getattr(self.generator, "startup_metrics",
                                             {})
        if self._is_external_grpc_engine():
            executor = getattr(self.generator, "_executor", None)
            engine_server_info = getattr(executor, "engine_server_info", None)
            engine_block = getattr(executor, "engine_block", None)
            if callable(engine_server_info) and callable(engine_block):
                content.update(engine_server_info())
                content["engine"] = engine_block()
        reply_headers = None
        if challenge is not None:
            reply_headers = build_context_cancellation_headers(
                self._internal_disagg_auth_key, "probe-result", {
                    "challenge": challenge,
                    "supported":
                    content["supports_logical_context_cancellation"]
                })
            reply_headers["Cache-Control"] = "no-store"
        return JSONResponse(content=content, headers=reply_headers)

    async def openai_image_generation(self, request: ImageGenerationRequest,
                                      raw_request: Request) -> Response:
        """OpenAI-compatible image generation endpoint.

        Follows the OpenAI Images API specification for image generation,
        with ``request.format`` extended to accept tensor payloads
        (``"safetensors"``/``"pt"``) alongside the PNG/WebP/JPEG encoders.
        """
        request_received = raw_request.state.server_arrival_time
        try:
            image_id = f"image_{uuid.uuid4().hex}"

            path_error = self._reject_disabled_path(request.response_format)
            if path_error is not None:
                return path_error

            # Client-side ValueErrors from request translation and
            # parameter validation are 400. Serialization failures below
            # (server-side: missing media, inconsistent batch) fall
            # through to the outer ``except Exception`` → 500 so the
            # client doesn't get blamed for a server-internal failure.
            try:
                params = await self._parse_visual_gen_params(request)
                logger.info(
                    f"Generating image: {image_id} with params: {params} and prompt: {request.prompt}"
                )
                image_gen_start = time.perf_counter()
                # Offload the blocking resolve/enqueue off the event loop but
                # await it (bad params → 400 here); then await generation.
                handle = await asyncio.to_thread(self.generator.generate_async,
                                                 request.prompt, params)
                output = await handle.aresult()
            except ValueError as exc:
                logger.error(f"Image request error: {exc}")
                return self.create_error_response(
                    message=str(exc),
                    status_code=HTTPStatus.BAD_REQUEST,
                )

            if output.image is None:
                return self.create_error_response(
                    message="Image generation failed",
                    err_type="InternalServerError",
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )

            if is_tensor_format(request.format):
                # Tensor payloads carry every populated modality in a
                # single file. Match the image-encoder fan-out by
                # emitting one ``ImageObject`` per batch item.
                from tensorrt_llm.media.tensor_payload import infer_batch_size

                ext = f".{request.format}"
                batch_size = infer_batch_size(output)
                if request.response_format == "b64_json":
                    data = [
                        ImageObject(
                            b64_json=base64.b64encode(
                                output._save_bytes(
                                    request.format,
                                    batch_index=i)).decode("utf-8"),
                            revised_prompt=request.prompt,
                        ) for i in range(batch_size)
                    ]
                else:
                    paths_in = [
                        self.media_storage_path / f"{image_id}_{i}{ext}"
                        for i in range(batch_size)
                    ]
                    # Report the paths save() actually wrote, not paths_in --
                    # save() may normalize (e.g. fill a missing extension), so
                    # its return is the on-disk location the client will open().
                    saved = output.save(paths_in, format=request.format)
                    data = [
                        self._image_object(request, raw_request, image_id, i,
                                           saved[i]) for i in range(batch_size)
                    ]
                response = ImageGenerationResponse(
                    created=int(time.time()),
                    data=data,
                    output_format=request.format,
                    size=f"{params.width}x{params.height}",
                )
            else:
                output_images = _normalize_image_output(output.image)
                # Pillow's format name is the upper-case form of our
                # request token. The on-disk extension matches the
                # request token directly; ``.jpeg`` is interchangeable
                # with ``.jpg`` for Pillow, the OS, and the OpenAI API.
                pil_format = request.format.upper()
                ext = f".{request.format}"
                if request.response_format == "b64_json":
                    data = [
                        ImageObject(
                            b64_json=base64.b64encode(
                                image_to_bytes(
                                    image, format=pil_format)).decode("utf-8"),
                            revised_prompt=request.prompt,
                        ) for image in output_images
                    ]
                else:
                    data = []
                    for i, image in enumerate(output_images):
                        path = self.media_storage_path / f"{image_id}_{i}{ext}"
                        path.write_bytes(
                            image_to_bytes(image, format=pil_format))
                        data.append(
                            self._image_object(request, raw_request, image_id,
                                               i, path))
                response = ImageGenerationResponse(
                    created=int(time.time()),
                    data=data,
                    output_format=request.format,
                    size=f"{params.width}x{params.height}",
                )

            latency = time.perf_counter() - image_gen_start  # seconds
            metrics = output.metrics
            generation = metrics.generation if metrics is not None else 0.0
            denoise = metrics.denoise if metrics is not None else 0.0
            logger.info(f"Image {image_id} generated and encoded: "
                        f"latency={latency:.3f}s generation={generation:.3f}s "
                        f"denoise={denoise:.3f}s")
            total = self._adjusted_steady_clock.now() - request_received
            headers = build_visual_gen_timing_headers(
                build_visual_gen_server_timings(metrics, total=total))

            return JSONResponse(content=response.model_dump(), headers=headers)

        except Exception as e:
            logger.error(traceback.format_exc())
            return self.create_error_response(
                message=str(e),
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    async def get_image_content(
        self,
        image_id: str,
        raw_request: Request,
        i: int = 0,
    ) -> Response:
        """Serve a generated image by ID and batch index.

        ``GET /v1/images/{image_id}/content?i=<batch_index>`` returns
        the image file the corresponding ``POST /v1/images/generations``
        wrote into ``media_storage_path``. ``i`` defaults to ``0`` for
        single-image requests; URL responses for ``n > 1`` requests
        carry ``?i=N`` per item.
        """
        for ext in (".png", ".webp", ".jpg", ".jpeg", ".safetensors", ".pt"):
            candidate = self.media_storage_path / f"{image_id}_{i}{ext}"
            if candidate.exists():
                media_type = ("application/octet-stream"
                              if ext in (".safetensors", ".pt") else
                              f"image/{ext.lstrip('.').replace('jpg', 'jpeg')}")
                return FileResponse(
                    str(candidate),
                    media_type=media_type,
                    filename=candidate.name,
                )
        return self.create_error_response(
            message=f"Image {image_id!r} (batch index {i}) not found",
            err_type="NotFoundError",
            status_code=HTTPStatus.NOT_FOUND,
        )

    @staticmethod
    def _build_image_content_url(raw_request: Request, image_id: str,
                                 i: int) -> str:
        """Return a fetchable HTTP URL for a generated image item."""
        base = str(raw_request.base_url).rstrip("/")
        return f"{base}/v1/images/{image_id}/content?i={i}"

    def _reject_disabled_path(
            self, response_format: Optional[str]) -> Optional[Response]:
        """Return a 400 when ``response_format='path'`` but it is disabled.

        See :func:`path_response_is_disabled`. Returns ``None`` when allowed.
        """
        if response_format != "path":
            return None
        if path_response_is_disabled():
            return self.create_error_response(
                "response_format='path' is disabled on this server "
                "(TRTLLM_MEDIA_DISABLE_PATH_RESPONSE=1); it returns "
                "server-side filesystem paths and is only meaningful for "
                "co-located clients.",
                err_type="BadRequestError",
                status_code=HTTPStatus.BAD_REQUEST,
            )
        return None

    async def _parse_visual_gen_params(
        self, request: Union[ImageGenerationRequest, ImageEditRequest,
                             VideoGenerationRequest]
    ) -> "VisualGenParams":
        """Translate a VisualGen request with `parse_visual_gen_params`.

        A request that reads files (a ``format='path'`` reference or an
        upload) is parsed on the media-load pool, which bounds how many
        requests read at once; a read keeps its worker until it finishes,
        even after its request is cancelled. Any other request is parsed
        inline.
        """
        if not request_reads_files(request):
            return parse_visual_gen_params(request, self.generator)
        return await asyncio.get_running_loop().run_in_executor(
            self._media_load_executor, parse_visual_gen_params, request,
            self.generator)

    def _image_object(self, request: Union[ImageGenerationRequest,
                                           ImageEditRequest],
                      raw_request: Request, image_id: str, i: int,
                      path: Path) -> ImageObject:
        """Build the per-item ``ImageObject`` for the ``path``/``url`` transports.

        ``b64_json`` is handled separately. Shared by the generation
        (tensor + encoder) and edit routes so they cannot drift when a
        transport changes.
        """
        if request.response_format == "path":
            return ImageObject(path=str(path), revised_prompt=request.prompt)
        return ImageObject(url=self._build_image_content_url(
            raw_request, image_id, i),
                           revised_prompt=request.prompt)

    async def _parse_image_edit_request(
        self,
        raw_request: Request,
    ) -> ImageEditRequest:
        """Parse an image edit request from JSON or multipart form data."""
        content_type = raw_request.headers.get("content-type", "")
        normalized_content_type = content_type.lower()

        if "application/json" in normalized_content_type:
            body = await raw_request.json()
            if not isinstance(body, dict):
                raise ValueError(
                    "JSON image edit request body must be an object")
            return ImageEditRequest(**body)

        if "multipart/form-data" in normalized_content_type:
            form = await raw_request.form()
            data = {}
            for key in form:
                values = form.getlist(key)
                if key == "image":
                    values = [
                        value for value in values
                        if not (isinstance(value, str) and value == "")
                    ]
                    if not values:
                        continue
                    data[key] = values if len(values) > 1 else values[-1]
                    continue

                value = values[-1]
                if key == "extra_params":
                    if value == "":
                        continue
                    if not isinstance(value, str):
                        raise ValueError(
                            "'extra_params' must be a JSON object string")
                    try:
                        data[key] = json.loads(value)
                    except (json.JSONDecodeError, TypeError) as exc:
                        raise ValueError(
                            f"'extra_params' must be a JSON object string; {exc}"
                        ) from exc
                    continue
                if value == "":
                    continue
                data[key] = value
            return ImageEditRequest(**data)

        raise ValueError(
            f"Unsupported content-type: {content_type}. Use 'application/json' or 'multipart/form-data'"
        )

    async def openai_image_edit(self, raw_request: Request) -> Response:
        """OpenAI-compatible image editing endpoint."""
        request_received = raw_request.state.server_arrival_time
        if not self._supports_image_edit():
            return self._create_not_supported_error(
                "Image editing is not supported by the loaded visual generation model."
            )

        try:
            image_id = f"image_{uuid.uuid4().hex}"

            try:
                request = await self._parse_image_edit_request(raw_request)
                path_error = self._reject_disabled_path(request.response_format)
                if path_error is not None:
                    return path_error
                params = await self._parse_visual_gen_params(request)
                logger.info(
                    f"Editing image: {image_id} with params: {params} and prompt: {request.prompt}"
                )
                image_edit_start = time.perf_counter()

                submission_ready = asyncio.Event()

                async def _submit() -> "VisualGenResult":
                    await submission_ready.wait()
                    return await asyncio.to_thread(
                        self.generator.generate_async, request.prompt, params)

                submission = asyncio.create_task(_submit())
                self._image_edit_submissions.add(submission)
                submission.add_done_callback(
                    self._image_edit_submissions.discard)
                submission_ready.set()

                async def _submit_and_wait() -> "VisualGenOutput":
                    handle = await asyncio.shield(submission)
                    return await handle.aresult()

                # Keep ownership across both awaits even if the request goes
                # away: generation cannot be cancelled, so consume its result.
                task = asyncio.create_task(_submit_and_wait())
                self._image_edit_tasks.add(task)
                task.add_done_callback(
                    functools.partial(self._on_image_edit_task_done,
                                      submission=submission))
                output = await asyncio.shield(task)
            except ValidationError as exc:
                return render_visual_gen_validation_error(
                    exc, self.create_error_response)
            except ValueError as exc:
                logger.error(f"Image edit request error: {exc}")
                return self.create_error_response(
                    message=str(exc),
                    status_code=HTTPStatus.BAD_REQUEST,
                )

            if output.image is None:
                return self.create_error_response(
                    message="Image editing failed",
                    err_type="InternalServerError",
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )

            # Model-specific ``extra_params`` stay pipeline-owned. Layered
            # image-edit models such as Qwen-Image-Layered use
            # ``save_layers_to_grid`` to pack all layers into one image here.
            output_images = _normalize_image_output(output.image)
            output_size = _image_output_size(
                output_images[0]) if output_images else None
            pil_format = request.output_format.upper()
            ext = f".{request.output_format}"
            if request.response_format == "b64_json":
                data = [
                    ImageObject(
                        b64_json=base64.b64encode(
                            image_to_bytes(image,
                                           format=pil_format)).decode("utf-8"),
                        revised_prompt=request.prompt,
                    ) for image in output_images
                ]
            else:
                data = []
                for i, image in enumerate(output_images):
                    path = self.media_storage_path / f"{image_id}_{i}{ext}"
                    path.write_bytes(image_to_bytes(image, format=pil_format))
                    data.append(
                        self._image_object(request, raw_request, image_id, i,
                                           path))

            response = ImageGenerationResponse(
                created=int(time.time()),
                data=data,
                output_format=request.output_format,
                size=output_size,
            )

            latency = time.perf_counter() - image_edit_start
            metrics = output.metrics
            generation = metrics.generation if metrics is not None else 0.0
            denoise = metrics.denoise if metrics is not None else 0.0
            logger.info(f"Image {image_id} edited and encoded: "
                        f"latency={latency:.3f}s generation={generation:.3f}s "
                        f"denoise={denoise:.3f}s")
            total = self._adjusted_steady_clock.now() - request_received
            headers = build_visual_gen_timing_headers(
                build_visual_gen_server_timings(metrics, total=total))

            return JSONResponse(content=response.model_dump(), headers=headers)

        except ValidationError as exc:
            return render_visual_gen_validation_error(
                exc, self.create_error_response)
        except Exception as e:
            logger.error(traceback.format_exc())
            return self.create_error_response(
                message=str(e),
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    async def _wait_for_frontend_affinity_ports(self) -> None:
        """Wait for attached affinity listeners before advertising this worker.

        Raises:
            RuntimeError: Attached listeners exceed the launcher startup budget.
        """
        mode = self._multi_frontend
        if mode is None or not mode.is_launcher:
            return
        ports = _frontend_affinity_ports(
            self.port, mode.num_frontends,
            self.generator.args.serve_frontend_affinity_port_stride)[1:]
        if not ports:
            return
        host = {
            "0.0.0.0": "127.0.0.1",  # nosec B104 - probe target, not binding
            "::": "::1"
        }.get(self.host, self.host)

        async def wait_for_port(port: int) -> None:
            while True:
                try:
                    _, writer = await asyncio.open_connection(host, port)
                except OSError:
                    await asyncio.sleep(0.1)
                else:
                    writer.close()
                    await writer.wait_closed()
                    return

        timeout = _frontend_ready_timeout_s()
        try:
            await asyncio.wait_for(asyncio.gather(*(wait_for_port(port)
                                                    for port in ports)),
                                   timeout=timeout)
        except asyncio.TimeoutError as error:
            raise RuntimeError(
                "Attached frontend affinity ports not listening within "
                f"{timeout:g}s (TLLM_FRONTEND_READY_TIMEOUT)") from error

    async def __call__(self,
                       host: str,
                       port: int,
                       sockets: list[socket.socket] | None = None) -> None:
        # Store the binding address for server registration
        self.binding_addr = f"http://{host}:{port}"
        self.host = host
        self.port = port
        if (self._multi_frontend is not None
                and self._multi_frontend.is_launcher
                and self._frontend_affinity_ready_path is not None):
            self._frontend_affinity_ready_path.unlink(missing_ok=True)
        # Without graceful_shutdown_timeout, uvicorn keeps its default and
        # waits for every request handler during graceful shutdown.
        config_kwargs = {}
        shutdown_timeout = self.graceful_shutdown_timeout
        if shutdown_timeout is not None:
            config_kwargs["timeout_graceful_shutdown"] = shutdown_timeout
            logger.info(f"graceful_shutdown_timeout={shutdown_timeout}: "
                        "uvicorn graceful shutdown cancels request handlers "
                        f"still running after {shutdown_timeout}s")
        config = uvicorn.Config(self.app,
                                host=host,
                                port=port,
                                log_level="info",
                                timeout_keep_alive=TIMEOUT_KEEP_ALIVE,
                                **config_kwargs)
        server = create_uvicorn_server(config)

        if self._launcher_watchdog is not None:
            try:
                await self._launcher_watchdog.wait_until_ready()
            except BaseException:
                await self._launcher_forwarder.close()
                raise

        async def _register_after_serving() -> None:
            with _StartupTimer("http_server_start"):
                while not server.started:
                    await asyncio.sleep(0.1)
            try:
                await self._wait_for_frontend_affinity_ports()
                if server.should_exit:
                    return
                if (self._multi_frontend is not None
                        and self._multi_frontend.is_launcher
                        and self._frontend_affinity_ready_path is not None):
                    self._frontend_affinity_ready_path.touch()
                self._frontend_affinity_ready = True
                if self.disagg_cluster_worker:
                    with _StartupTimer(
                            f"service_registration/{self.disagg_cluster_worker.worker_info.worker_id}"
                    ):
                        await self.disagg_cluster_worker.register_worker(
                            validator=lambda: not server.should_exit)
            except Exception as error:
                logger.error(f"Frontend startup failed: {error}")
                server.should_exit = True
                raise

        registration_task = asyncio.create_task(_register_after_serving())
        self._registration_task = registration_task
        try:
            await serve_uvicorn(server, sockets, "Server failed to start")
            if registration_task.done() and not registration_task.cancelled():
                await registration_task
        finally:
            registration_task.cancel()
            await asyncio.gather(registration_task, return_exceptions=True)
            self._registration_task = None
