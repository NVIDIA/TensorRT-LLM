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

# Adapted from
# https://github.com/vllm-project/vllm/blob/4db5176d9758b720b05460c50ace3c01026eb158/vllm/entrypoints/openai/protocol.py
import base64
import math
import time
import uuid
from typing import (Any, Dict, List, Literal, Mapping, Optional, Sequence,
                    Tuple, Union)

import torch
import xgrammar
from fastapi import UploadFile
from openai.types.chat import ChatCompletionAssistantMessageParam
from openai.types.chat import \
    ChatCompletionContentPartParam as OpenAIChatCompletionContentPartParam
from openai.types.chat import \
    ChatCompletionMessageParam as OpenAIChatCompletionMessageParam
from openai.types.responses import (
    ResponseCodeInterpreterCallCodeDeltaEvent,
    ResponseCodeInterpreterCallCodeDoneEvent,
    ResponseCodeInterpreterCallCompletedEvent,
    ResponseCodeInterpreterCallInProgressEvent,
    ResponseCodeInterpreterCallInterpretingEvent, ResponseCompletedEvent,
    ResponseContentPartAddedEvent, ResponseContentPartDoneEvent,
    ResponseCreatedEvent, ResponseFormatTextConfig, ResponseFunctionToolCall,
    ResponseInProgressEvent, ResponseInputItemParam, ResponseOutputItem,
    ResponseOutputItemAddedEvent, ResponseOutputItemDoneEvent, ResponsePrompt,
    ResponseReasoningItem, ResponseReasoningTextDeltaEvent,
    ResponseReasoningTextDoneEvent, ResponseStatus, ResponseTextConfig,
    ResponseWebSearchCallCompletedEvent, ResponseWebSearchCallInProgressEvent,
    ResponseWebSearchCallSearchingEvent)
from openai.types.responses.response import IncompleteDetails, ToolChoice
from openai.types.responses.tool import Tool
from openai.types.shared import Metadata, Reasoning
from openai_harmony import ReasoningEffort
from pydantic import (AliasChoices, BaseModel, ConfigDict, Field,
                      NonNegativeInt, PositiveInt, PrivateAttr, field_validator,
                      model_serializer, model_validator)
from typing_extensions import Annotated, Required, TypeAlias, TypedDict

from tensorrt_llm.executor.request import LoRARequest
from tensorrt_llm.inputs.media_io import MediaModality
from tensorrt_llm.inputs.multimodal import _validate_media_io_kwargs
from tensorrt_llm.kv_hints import KvHintsEnvelope
from tensorrt_llm.kv_hints.protocol import admit_kv_hints
from tensorrt_llm.llmapi import ConversationParams as LlmConversationParams
from tensorrt_llm.llmapi import DisaggregatedParams as LlmDisaggregatedParams
from tensorrt_llm.llmapi import DisaggScheduleStyle, GuidedDecodingParams
from tensorrt_llm.llmapi.reasoning_parser import (IdentityReasoningParser,
                                                  ReasoningParserFactory)
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import (EmbeddingBias, SamplingParams,
                                          check_logprobs_limit,
                                          validate_thinking_token_budget)
from tensorrt_llm.scheduling_params import AgentHierarchy
from tensorrt_llm.serve.serving_extensions import (structured_output_format_for,
                                                   validate_tools_for)
from tensorrt_llm.visual_gen.params import MediaRole

_LOGIT_BIAS_MIN = -100.0
_LOGIT_BIAS_MAX = 100.0

# Beam-search stopping mode as exposed over HTTP, mirroring the HuggingFace
# Transformers interface. The engine encodes it as an integer, but that encoding
# is an implementation detail and is kept out of the public schema.
EarlyStopping: TypeAlias = Union[bool, Literal["never"]]


def _early_stopping_to_int(value: Optional[EarlyStopping]) -> Optional[int]:
    """Translate the HF-style tri-state into the engine's integer encoding.

    Mirrors ``BeamSearchEarlyStop``: ``False`` -> 0, ``True`` -> 1,
    ``"never"`` -> 2. ``None`` stays unset so the engine picks its default.
    """
    if value is None:
        return None
    if value == "never":
        return 2
    # NB: bool is a subclass of int, so this yields 1/0 for True/False.
    return int(value)


def ensure_request_chat_template_allowed(request: Any,
                                         allow_request_chat_template: bool):
    if (getattr(request, "chat_template", None) is not None
            and not allow_request_chat_template):
        raise ValueError(
            "chat_template cannot be supplied per request unless request-level "
            "chat templates are enabled at server startup.")


def _logit_bias_to_embedding_bias(
        logit_bias: Optional[Dict[str, float]],
        vocab_size: Optional[int],
        materialize: bool = True) -> Optional[EmbeddingBias]:
    """Convert OpenAI logit_bias dict to sparse embedding_bias for sampling.

    With ``materialize=False`` the dict is only validated and None is returned,
    for a generator that takes ``logit_bias`` as data.
    """
    if logit_bias is None:
        return None
    if vocab_size is None:
        raise ValueError(
            "logit_bias requires a tokenizer, but the server was started "
            "without one (e.g. num_postprocess_workers > 0). "
            "Remove logit_bias from your request or set num_postprocess_workers=0."
        )
    elif vocab_size <= 0:
        raise ValueError("vocab_size must be positive when logit_bias is used")

    embedding_bias_dict: Optional[Dict[int,
                                       float]] = {} if materialize else None

    # Apply biases for specified token IDs
    for token_str, bias in logit_bias.items():
        try:
            token_id = int(token_str)
        except ValueError as e:
            if "invalid literal" in str(e):
                raise ValueError(
                    f"Invalid logit_bias key '{token_str}': must be a valid integer token ID"
                )
            raise
        if not 0 <= token_id < vocab_size:
            raise ValueError(
                f"Token ID {token_id} out of vocabulary range [0, {vocab_size})"
            )
        try:
            bias_value = float(bias)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"logit_bias value for token ID {token_id} must be a number"
            ) from e
        if not math.isfinite(bias_value):
            raise ValueError(f"logit_bias value for token ID {token_id} "
                             "must be finite")
        if not _LOGIT_BIAS_MIN <= bias_value <= _LOGIT_BIAS_MAX:
            raise ValueError(
                f"logit_bias value for token ID {token_id} must be in "
                f"[{_LOGIT_BIAS_MIN:g}, {_LOGIT_BIAS_MAX:g}]")
        if embedding_bias_dict is not None:
            embedding_bias_dict[
                token_id] = bias_value  # if several keys resolve to same token_id, last one wins

    if embedding_bias_dict is None:
        return None
    return tuple(
        sorted(embedding_bias_dict.items(),
               key=lambda idx_and_val: idx_and_val[0]))


class OpenAIBaseModel(BaseModel):
    # OpenAI API does not allow extra fields & allow to initialize by both alias and field name
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @field_validator("kv_hints", mode="before", check_fields=False)
    @classmethod
    def admit_hint_envelope(cls, value: Any) -> Optional[KvHintsEnvelope]:
        """Apply optional-hint admission before nested schema validation.

        Args:
            value: The decoded hint field from a trusted ingress.

        Returns:
            Supported metadata or None for ignored hints, including malformed
            envelopes. Validation of other request fields remains unchanged.
        """
        return admit_kv_hints(value)


class SpeculativeDecodingStats(OpenAIBaseModel):
    """Per-request speculative-decoding acceptance for one generated sequence.

    Opt-in: emitted only when the server sets per_request_spec_decode_stats.
    Absent entirely when the request drafted nothing. PyTorch backend only.

    ``mean acceptance length`` is deliberately not a field here: it is already
    reported per choice as ``avg_decoded_tokens_per_iter``, and duplicating it
    would let the two drift. Consumers derive it as
    ``1 + total_accepted_draft_tokens / num_spec_steps``.

    Three identities hold on every emitted record, and a consumer may rely on
    them:

    * ``sum(acceptance_histogram) == num_spec_steps``
    * ``sum(j * acceptance_histogram[j]) == total_accepted_draft_tokens``
    * ``total_accepted_draft_tokens <= total_draft_tokens``
    """

    acceptance_rate: float = Field(
        description="Accepted draft tokens divided by proposed draft tokens.")
    total_accepted_draft_tokens: int = Field(
        description="Draft tokens accepted across the request, excluding the "
        "always-accepted bonus token.")
    total_draft_tokens: int = Field(
        description="Draft tokens proposed across the request. For tree "
        "drafting this counts paths, not tree nodes, mirroring the "
        "getMaxDraftPathLen clamp in updateNumTokensPerIteration.")
    num_spec_steps: int = Field(
        description="Verify steps performed for the request. Equals the sum of "
        "acceptance_histogram.")
    acceptance_histogram: List[int] = Field(
        description="Dense histogram indexed by accepted-draft count: entry j "
        "is the number of verify steps that accepted exactly j draft tokens. "
        "Tree-agnostic -- it records output lengths per step and encodes no "
        "parent/child structure.")
    num_spec_tokens: Optional[int] = Field(
        default=None,
        description="Maximum draft length per step, when the run has a fixed "
        "bound. None under draft_len_schedule, where the bound varies by batch "
        "size.")


class _OmitsAbsentSpecDecodeStats(OpenAIBaseModel):
    """Drops ``speculative_decoding`` from serialized output when it is absent.

    Per-request spec-decode stats are off by default, so without this every
    response on the paths that serialize with a plain ``model_dump()`` -- the
    non-streaming chat and completions responses, and the completions stream
    (``exclude_unset=False``) -- would gain ``"speculative_decoding": null`` for
    every user, whether or not they enabled ``per_request_spec_decode_stats``.

    Scoped to this one field on purpose. Blanket ``exclude_none`` would also
    strip unrelated optional fields that clients may rely on being present, and
    the dump calls are spread across the serving layer rather than funnelled
    through one place where an ``exclude=`` argument could be applied.
    """

    @model_serializer(mode="wrap")
    def _omit_absent_spec_decode_stats(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("speculative_decoding",
                                               ...) is None:
            data.pop("speculative_decoding", None)
        return data


class StreamOptions(OpenAIBaseModel):
    include_usage: Optional[bool] = True
    continuous_usage_stats: Optional[bool] = False


class PromptTokensDetails(OpenAIBaseModel):
    cached_tokens: int = 0


class UsageInfo(OpenAIBaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0
    completion_tokens: Optional[int] = 0
    prompt_tokens_details: Optional[PromptTokensDetails] = None


class ModelCard(OpenAIBaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "tensorrt_llm"


class ModelList(OpenAIBaseModel):
    object: str = "list"
    data: List[ModelCard] = Field(default_factory=list)


class TokenizeRequest(OpenAIBaseModel):
    """Request body for the ``POST /_internal/tokenize`` endpoint.

    Asks the server to encode some text into the token-id sequence its
    loaded tokenizer would produce, without running any generation.

    Only plain-text ``prompt`` tokenization is supported. A ``messages``
    path was intentionally left out: to be meaningful it must reuse the full
    ``/v1/chat/completions`` preprocessing (server chat template, tools,
    documents, template kwargs, model-type resolution, multimodal handling),
    otherwise the returned token ids would silently diverge from the actual
    inference prompt. It can be added once that path is shared.

    Fields:
        model: Target model name. Accepted for compatibility with
            multi-model routers but ignored -- the server always tokenizes
            against its own loaded model.
        prompt: Plain text to tokenize directly via ``tokenizer.encode``.
    """

    model: Optional[str] = None
    prompt: str


class TokenizeResponse(OpenAIBaseModel):
    """Response body for the ``POST /_internal/tokenize`` endpoint.

    Fields:
        count: Number of tokens in the encoded sequence. Always populated;
            clients needing only the length can ignore ``tokens``.
        tokens: The encoded token ids. Kept ``Optional`` so future
            count-only variants can omit it without breaking the schema.
    """

    count: int
    tokens: Optional[List[int]] = None


class ResponseFormat(OpenAIBaseModel):
    type: Literal["text", "json", "json_schema", "json_object", "regex", "ebnf",
                  "structural_tag"]
    schema: Optional[dict] = None
    json_schema: Optional[dict] = None
    regex: Optional[str] = None
    ebnf: Optional[str] = None
    format: Optional[xgrammar.structural_tag.Format] = None


class DisaggregatedParams(OpenAIBaseModel):
    request_type: str
    first_gen_tokens: Optional[List[int]] = None
    first_gen_log_probs: Optional[List] = None
    first_gen_logits: Optional[List] = None
    ctx_request_id: Optional[int] = None
    encoded_opaque_state: Optional[str] = None
    draft_tokens: Optional[List[int]] = None
    disagg_request_id: Optional[int] = None
    ctx_dp_rank: Optional[int] = None
    ctx_info_endpoint: Optional[str] = None
    schedule_style: Optional[DisaggScheduleStyle] = None
    ctx_usage: Optional[UsageInfo] = None
    remote_tail_start: Optional[NonNegativeInt] = Field(
        default=None,
        description=
        "Prompt-token boundary transferred by a remote-tail context worker.")
    multimodal_positions: Optional[List[NonNegativeInt]] = Field(
        default=None,
        description="Prompt-token offset of each multimodal item.")
    multimodal_lengths: Optional[List[PositiveInt]] = Field(
        default=None, description="Prompt-token count of each multimodal item.")
    # TODO(TRTLLM-12407): Multimodal E/PD over trtllm-serve needs these protocol fields too:
    # encoder embedding handles, multimodal hashes, and optional mRoPE handles.
    # Add them here and in to_disaggregated_params()/to_llm_disaggregated_params()
    # before routing MM encoder -> context -> generation through OpenAI protocol.
    # Orchestrator -> context-worker instruction: return prompt_token_ids as a
    # base64 int32 buffer (prompt_token_ids_b64) instead of a JSON int array.
    return_prompt_token_ids_b64: bool = False
    # Context worker -> generation worker: the reasoning mode the context
    # worker read off the prompt it rendered. The generation worker only sees
    # prompt_token_ids, so it cannot resolve this for itself.
    resolved_thinking: Optional[bool] = None
    # Orchestrator -> generation worker: seconds since arrival at the orchestrator.
    orig_elapsed_s: Optional[float] = None

    @model_validator(mode="after")
    def validate_multimodal_spans(self) -> "DisaggregatedParams":
        if (self.multimodal_positions is None) != (self.multimodal_lengths
                                                   is None):
            raise ValueError(
                "multimodal_positions and multimodal_lengths must be provided together"
            )
        if (self.multimodal_positions is not None and len(
                self.multimodal_positions) != len(self.multimodal_lengths)):
            raise ValueError(
                "multimodal_positions and multimodal_lengths must have the same length"
            )
        return self


class ConversationParams(OpenAIBaseModel):
    model_config = ConfigDict(extra="forbid",
                              populate_by_name=True,
                              validate_assignment=True)

    conversation_id: str = Field(
        description=("Stable multi-turn conversation id used for routing"), )

    # Forwarded as a header; excluded from the request body for older workers.
    subagent_affinity_id: Optional[str] = Field(
        default=None,
        exclude=True,
        description=("Server-private parent-session id for sub-agent routing "
                     "affinity; forwarded to workers as a header, never in the "
                     "body."))

    # The server generated conversation_id for one request; it never recurs.
    _generated_for_one_request: bool = PrivateAttr(default=False)

    @classmethod
    def for_one_request(cls, conversation_id: str) -> "ConversationParams":
        """Params with a ``conversation_id`` generated for one request."""
        params = cls(conversation_id=conversation_id)
        params._generated_for_one_request = True
        return params

    @property
    def generated_for_one_request(self) -> bool:
        """Whether ``conversation_id`` was generated for one request."""
        return self._generated_for_one_request

    @field_validator("conversation_id", mode="before")
    @classmethod
    def validate_conversation_id(cls, value: Any) -> str:
        if value is None:
            raise ValueError("conversation_id must be non-empty")
        conversation_id = str(value).strip()
        if not conversation_id:
            raise ValueError("conversation_id must be non-empty")
        return conversation_id


class ErrorResponse(OpenAIBaseModel):
    object: str = "error"
    message: str
    type: str
    param: Optional[str] = None
    # HTTP status by default; a machine-readable string for conditions that
    # define one (e.g. "context_length_exceeded", matching OpenAI).
    code: Union[int, str]


# A longer location segment, such as an unknown field name, is cut short so
# the error cannot echo an arbitrarily long name back.
_MAX_LOCATION_SEGMENT_CHARS = 64
_MAX_DESCRIBED_ERRORS = 20
_MAX_VALIDATION_ERROR_CHARS = 256
_MAX_VALIDATION_MESSAGE_CHARS = 4096

# Schema names pydantic tags a scalar union member with.
_SCALAR_MEMBER_TAGS = frozenset({"str", "int", "float", "bool", "bytes"})

# FastAPI request-part prefixes that identify where a validation error came
# from rather than a parameter name in the client's request.
_REQUEST_LOCATION_PREFIXES = frozenset(
    {"body", "query", "path", "header", "cookie"})


def _is_union_member_tag(segment: Any) -> bool:
    """Whether a location segment names a union member rather than a field.

    Pydantic tags each member's errors with the member: a model or TypedDict
    by its class name, any other type by its schema name ('str',
    'list[...]', 'function-after[...]'). Request field names are lowercase,
    but a key the client sent need not be; _union_member_tag_positions keeps
    such a key.
    """
    return isinstance(segment,
                      str) and ("[" in segment or segment[:1].isupper()
                                or segment in _SCALAR_MEMBER_TAGS)


# Error types whose last location segment is a key the client sent or a field
# the schema requires, never a union member.
_KEY_NAMING_ERROR_TYPES = frozenset({"extra_forbidden", "missing"})


def _union_member_tag_positions(error: Mapping[str, Any]) -> List[int]:
    """Where an error's location names a union member rather than a field.

    The last segment of an unknown or missing parameter is that parameter's
    own name, whatever it looks like ('Temperature', 'list'), so it is never
    taken for a member.
    """
    loc = tuple(error.get("loc", ()))
    end = len(loc) - 1 if error.get("type") in _KEY_NAMING_ERROR_TYPES else len(
        loc)
    return [i for i in range(end) if _is_union_member_tag(loc[i])]


def _matched_union_member_errors(
        errors: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """The errors left once each union keeps only the members its value chose.

    A union reports every member's errors. Only a rejected role/type tag or
    a wrong member type rules out a member, not other literal fields such as
    tool-choice "mode". Bare literal alternatives can reject the value too;
    keep every diagnostic when all members reject it. When several members
    still survive, rank the one whose errors reach deepest (then with fewest
    errors) first so ``param`` and the leading sentence point at the closest
    match.
    """
    members_by_union: Dict[tuple, Dict[str, List[int]]] = {}
    field_depths: List[int] = []
    for index, error in enumerate(errors):
        loc = tuple(error.get("loc", ()))
        tag_positions = _union_member_tag_positions(error)
        field_depths.append(len(loc) - len(tag_positions))
        for depth in tag_positions:
            members = members_by_union.setdefault(loc[:depth], {})
            members.setdefault(loc[depth], []).append(index)
    dropped = set()
    surviving_by_union: Dict[tuple, Dict[str, List[int]]] = {}
    for prefix, members in members_by_union.items():
        rejected = {
            tag
            for tag, indices in members.items()
            if any((len(errors[i].get("loc", ())) == len(prefix) +
                    1 and errors[i].get("type") in {
                        "literal_error", "model_type", "model_attributes_type",
                        "dict_type", "list_type", "string_type"
                    }) or (errors[i].get("type") == "literal_error"
                           and len(errors[i].get("loc", ())) == len(prefix) +
                           2 and errors[i]["loc"][-1] in ("role", "type"))
                   for i in indices)
        }
        if len(rejected) < len(members):
            if rejected:
                for tag in rejected:
                    dropped.update(members[tag])
                surviving = {
                    tag: indices
                    for tag, indices in members.items() if tag not in rejected
                }
            else:
                surviving = members
            if len(surviving) > 1:
                surviving_by_union[prefix] = surviving

    order = [i for i in range(len(errors)) if i not in dropped]
    pos_of = {idx: pos for pos, idx in enumerate(order)}
    for prefix in sorted(surviving_by_union, key=len):
        members = surviving_by_union[prefix]
        live_members = {
            tag: [i for i in indices if i in pos_of]
            for tag, indices in members.items()
        }
        live_members = {tag: idxs for tag, idxs in live_members.items() if idxs}
        if len(live_members) <= 1:
            continue
        ranked_tags = sorted(
            live_members,
            key=lambda tag: (
                -max(field_depths[i] for i in live_members[tag]),
                len(live_members[tag]),
                min(pos_of[i] for i in live_members[tag]),
            ),
        )
        slots = sorted(pos_of[i] for idxs in live_members.values()
                       for i in idxs)
        reordered = [
            i for tag in ranked_tags
            for i in sorted(live_members[tag], key=pos_of.__getitem__)
        ]
        for slot, idx in zip(slots, reordered):
            order[slot] = idx
            pos_of[idx] = slot

    return [errors[i] for i in order]


def _error_location(error: Mapping[str, Any]) -> str:
    """The dotted place of a validation error within the request."""
    loc = tuple(error.get("loc", ()))
    member_tags = set(_union_member_tag_positions(error))
    segments = []
    for index, segment in enumerate(loc):
        # FastAPI prefixes request locations with the request part (body, query,
        # path, header, cookie); any later segment with that name is a field.
        if (index == 0 and segment
                in _REQUEST_LOCATION_PREFIXES) or index in member_tags:
            continue
        text = str(segment)
        if len(text) > _MAX_LOCATION_SEGMENT_CHARS:
            text = text[:_MAX_LOCATION_SEGMENT_CHARS] + "..."
        segments.append(text)
    return ".".join(segments)


def _with_period(text: str) -> str:
    return text if text.endswith(".") else f"{text}."


def _validation_error_text(error: Mapping[str, Any]) -> str:
    if error.get("type") == "value_error":
        ctx_err = (error.get("ctx") or {}).get("error")
        if ctx_err is not None:
            return str(ctx_err)
        msg = str(error.get("msg", ""))
        return msg.removeprefix("Value error, ")
    return str(error.get("msg", ""))


def summarize_validation_errors(
        errors: Sequence[Mapping[str, Any]],
        limit: int = _MAX_DESCRIBED_ERRORS) -> Tuple[str, Optional[str]]:
    """Describe HTTP-boundary validation errors with bounded messages.

    Each error is named by its dotted path in the request: "Unknown parameter:
    'store'.", "Missing required parameter: 'messages'.", "Invalid value for
    'messages.0.content': ...". Input dumps and rejected discriminator tags are
    omitted. Custom validator messages must not contain rejected values either.

    Args:
        errors: ``RequestValidationError.errors()`` of the rejected request.
        limit: How many errors to describe; the rest are only counted.

    Returns:
        The message, and the dotted location of the first error, or None when
        that error has no location in the request (the body is not valid JSON).
    """
    parts: List[str] = []
    param: Optional[str] = None
    errors = _matched_union_member_errors(errors)
    # A field that failed in several union members is described once.
    seen_locations = set()
    described = []
    for error in errors:
        location = _error_location(error)
        if error.get("type") != "json_invalid":
            if location in seen_locations:
                continue
            seen_locations.add(location)
        described.append((error, location))
    for index, (error, location) in enumerate(described):
        error_type = error.get("type", "")
        if error_type == "json_invalid":
            # The location is a character offset, not a parameter.
            reason = (error.get("ctx") or {}).get("error") or error.get(
                "msg", "")
            description = _with_period(
                f"The request body is not valid JSON: {reason}")
            location = ""
        elif error_type == "union_tag_invalid":
            # Pydantic's msg includes the rejected tag; these are schema text.
            context = error.get("ctx") or {}
            expected = context.get("expected_tags", "a valid tag")
            discriminator = context.get("discriminator", "the discriminator")
            description = (
                f"Invalid value for '{location}': expected {expected} "
                f"for {discriminator}.")
        elif error_type == "extra_forbidden":
            description = f"Unknown parameter: '{location}'."
        elif error_type == "missing":
            description = (f"Missing required parameter: '{location}'."
                           if location else "The request body is missing.")
        elif location:
            # A validator's own message is passed through as written, so a
            # validator in this module must not put a request value into it.
            description = _with_period(
                f"Invalid value for '{location}': {_validation_error_text(error)}"
            )
        else:
            description = _with_period(_validation_error_text(error))
        if index == 0:
            param = location or None
        if index < limit:
            parts.append(description[:_MAX_VALIDATION_ERROR_CHARS])
    if len(described) > limit:
        parts.append(f"({len(described) - limit} more errors not shown.)")
    message = " ".join(parts) or "The request body is invalid."
    return message[:_MAX_VALIDATION_MESSAGE_CHARS], param


def validation_error_envelope(message: str,
                              param: Optional[str]) -> Dict[str, Any]:
    """Build the OpenAI validation-error JSON envelope from a summary."""
    return {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": param,
            "code": None,
        }
    }


def validation_error_body(
        errors: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The OpenAI error envelope for a request that failed validation.

    Uses ``{"error": {"message", "type", "param", "code"}}`` with dotted
    ``param`` paths and ``code: null`` so OpenAI SDKs surface the message and
    clients checking for an ``error`` key still find one.
    """
    message, param = summarize_validation_errors(errors)
    return validation_error_envelope(message, param)


class CompletionLogProbs(OpenAIBaseModel):
    text_offset: List[int] = Field(default_factory=list)
    token_logprobs: List[Optional[float]] = Field(default_factory=list)
    tokens: List[str] = Field(default_factory=list)
    top_logprobs: List[Optional[Dict[str, float]]] = Field(default_factory=list)


class CompletionResponseChoice(_OmitsAbsentSpecDecodeStats):
    index: int
    text: str
    token_ids: Optional[List[int]] = None
    logprobs: Optional[CompletionLogProbs] = None
    context_logits: Optional[Union[List[float], List[List[
        float]]]] = None  # For reward models, the output is score logits instead of text.
    finish_reason: Optional[str] = None
    stop_reason: Optional[Union[int, str]] = Field(
        default=None,
        description=(
            "The stop string or token id that caused the completion "
            "to stop, None if the completion finished for some other reason "
            "including encountering the EOS token"),
    )
    disaggregated_params: Optional[DisaggregatedParams] = Field(default=None)
    avg_decoded_tokens_per_iter: Optional[float] = Field(default=None)
    speculative_decoding: Optional[SpeculativeDecodingStats] = Field(
        default=None)


class CompletionResponse(OpenAIBaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{str(uuid.uuid4().hex)}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionResponseChoice]
    usage: UsageInfo
    # Add prompt_tokens_ids to the response to remove the tokenization
    # in the generation server in disaggreated serving
    prompt_token_ids: Optional[Union[List[List[int]], List[int]]] = None


class CompletionResponseStreamChoice(_OmitsAbsentSpecDecodeStats):
    index: int
    text: str
    token_ids: Optional[List[int]] = None
    logprobs: Optional[CompletionLogProbs] = None
    finish_reason: Optional[str] = None
    stop_reason: Optional[Union[int, str]] = Field(
        default=None,
        description=(
            "The stop string or token id that caused the completion "
            "to stop, None if the completion finished for some other reason "
            "including encountering the EOS token"),
    )
    avg_decoded_tokens_per_iter: Optional[float] = Field(default=None)
    speculative_decoding: Optional[SpeculativeDecodingStats] = Field(
        default=None)


class CompletionStreamResponse(OpenAIBaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{str(uuid.uuid4().hex)}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = Field(default=None)


class EmbeddingRequest(OpenAIBaseModel):
    # OpenAI-compatible embeddings request.
    # https://platform.openai.com/docs/api-reference/embeddings/create
    model: str = Field(description="The model to use for the embedding.")
    input: Union[str, List[str], List[int], List[List[int]]] = Field(
        description="Text(s) or pre-tokenized token-id list(s) to embed. Accepts "
        "the four OpenAI forms: str, list[str], list[int], list[list[int]].")
    encoding_format: Literal["float", "base64"] = Field(
        default="float",
        description="Format of the returned embedding: a JSON array of floats "
        "(\"float\") or a base64-encoded string of packed little-endian float32 "
        "values (\"base64\").")
    dimensions: Optional[PositiveInt] = Field(
        default=None,
        description="Number of dimensions the resulting embedding should have. "
        "Only supported by Matryoshka-trained text-embedding models; rejected "
        "otherwise.")
    user: Optional[str] = Field(
        default=None,
        description="A stable identifier for the end-user (OpenAI-compatible; "
        "accepted but unused).")
    add_special_tokens: bool = Field(
        default=True,
        description=
        "TRT-LLM extension: whether to add the model's special tokens "
        "(e.g. [CLS]/[SEP]) when tokenizing string inputs. Default matches "
        "llm.encode(); encoder models such as BERT generally need them.")


class EmbeddingResponseData(OpenAIBaseModel):
    index: int = Field(
        description="Index of this embedding in the request's input list.")
    object: Literal["embedding"] = "embedding"
    embedding: Union[List[float], str] = Field(
        description=
        "The embedding: a list of floats for encoding_format=\"float\", "
        "or a base64 string of packed little-endian float32 values for "
        "encoding_format=\"base64\".")


class EmbeddingUsageInfo(OpenAIBaseModel):
    """Token usage for embeddings.

    OpenAI's embeddings `usage` object contains only `prompt_tokens` and
    `total_tokens` (no `completion_tokens`), unlike chat/completions.
    """
    prompt_tokens: int = Field(default=0,
                               description="Number of tokens in the input.")
    total_tokens: int = Field(
        default=0,
        description="Total tokens consumed (equal to prompt_tokens for "
        "embeddings).")


class EmbeddingResponse(OpenAIBaseModel):
    id: str = Field(default_factory=lambda: f"embd-{str(uuid.uuid4().hex)}")
    object: Literal["list"] = "list"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = Field(description="The model used for the embedding.")
    data: List[EmbeddingResponseData] = Field(
        description="The list of embeddings, one per input item.")
    usage: EmbeddingUsageInfo = Field(
        description="Token usage for the request.")


class RerankDocument(OpenAIBaseModel):
    text: str = Field(description="The document text.")


class RerankRequest(OpenAIBaseModel):
    """Request accepted by /rerank and /v1/rerank."""

    model: str | None = Field(default=None,
                              description="The model to use for reranking.")
    query: str = Field(min_length=1,
                       description="The search query to compare documents to.")
    documents: list[str | RerankDocument] = Field(
        min_length=1, description="The documents to rerank.")
    top_n: NonNegativeInt | None = Field(
        default=None,
        description="Maximum number of results to return; zero returns all.")
    return_documents: bool = Field(
        default=False,
        description="Whether each result should include its document text.")
    max_tokens_per_doc: PositiveInt | None = Field(
        default=None,
        description="Maximum number of document tokens included in each prompt."
    )
    instruction: str | None = Field(
        default=None,
        description="Optional task-specific instruction for Qwen3-Reranker.")


class RerankResult(OpenAIBaseModel):
    index: NonNegativeInt = Field(
        description="Index of the document in the request.")
    relevance_score: float = Field(ge=0.0,
                                   le=1.0,
                                   description="Document relevance score.")
    document: RerankDocument | None = Field(
        default=None, description="The document, when requested.")


class RerankUsageInfo(OpenAIBaseModel):
    prompt_tokens: NonNegativeInt = Field(
        default=0, description="Number of input tokens processed.")
    total_tokens: NonNegativeInt = Field(
        default=0,
        description="Total tokens processed, equal to prompt_tokens.")


class RerankResponse(OpenAIBaseModel):
    id: str = Field(default_factory=lambda: f"rerank-{uuid.uuid4().hex}")
    model: str = Field(description="The model used for reranking.")
    results: list[RerankResult] = Field(
        description="Results ordered by descending relevance.")
    usage: RerankUsageInfo = Field(description="Token usage for the request.")


class RerankV2Request(OpenAIBaseModel):
    """Cohere v2-compatible request accepted by /v2/rerank."""

    model: str = Field(description="The model to use for reranking.")
    query: str = Field(min_length=1,
                       description="The search query to compare documents to.")
    documents: list[str] = Field(min_length=1,
                                 description="The documents to rerank.")
    top_n: PositiveInt | None = Field(
        default=None, description="Maximum number of results to return.")
    max_tokens_per_doc: PositiveInt = Field(
        default=4096,
        description="Maximum number of document tokens included in each prompt."
    )
    priority: int = Field(
        default=0,
        ge=0,
        le=999,
        description=
        "Request priority; TensorRT-LLM currently supports only zero.")
    instruction: str | None = Field(
        default=None,
        description="TensorRT-LLM task-instruction extension for Qwen3-Reranker."
    )


class RerankV2Result(OpenAIBaseModel):
    index: NonNegativeInt = Field(
        description="Index of the document in the request.")
    relevance_score: float = Field(ge=0.0,
                                   le=1.0,
                                   description="Document relevance score.")


class RerankV2ApiVersion(OpenAIBaseModel):
    version: Literal["2"] = Field(default="2", description="API version.")


class RerankV2BilledUnits(OpenAIBaseModel):
    search_units: PositiveInt = Field(
        default=1, description="Number of billed search units.")


class RerankV2Meta(OpenAIBaseModel):
    api_version: RerankV2ApiVersion = Field(
        default_factory=RerankV2ApiVersion,
        description="Version metadata for the response.")
    billed_units: RerankV2BilledUnits = Field(
        default_factory=RerankV2BilledUnits,
        description="Billing metadata for the response.")


class RerankV2Response(OpenAIBaseModel):
    id: str = Field(default_factory=lambda: f"rerank-{uuid.uuid4().hex}")
    results: list[RerankV2Result] = Field(
        description="Results ordered by descending relevance.")
    meta: RerankV2Meta = Field(default_factory=RerankV2Meta,
                               description="Response metadata.")


def _response_format_to_guided_decoding_params(
    response_format: Optional[ResponseFormat],
    reasoning_parser: Optional[str] = None,
    chat_template_kwargs: Optional[Dict[str, Any]] = None,
) -> Optional[GuidedDecodingParams]:
    if response_format is None:
        guided_decoding_params = None
    elif response_format.type == "text":
        guided_decoding_params = None
    elif response_format.type == "json":
        if response_format.schema is None:
            raise ValueError(
                f"response_format.schema is required for response_format.type == {response_format.type!r}, but got None."
            )
        guided_decoding_params = GuidedDecodingParams(
            json=response_format.schema)
    elif response_format.type == "json_schema":
        if response_format.json_schema is None:
            raise ValueError(
                f"response_format.json_schema is required for response_format.type == {response_format.type!r}, but got None."
            )
        # OpenAI API spec wraps the actual JSON schema under a "schema" key.
        # Extract the actual schema if the wrapper format is used.
        json_schema = response_format.json_schema
        if isinstance(json_schema, dict) and "schema" in json_schema:
            json_schema = json_schema["schema"]
        guided_decoding_params = GuidedDecodingParams(json=json_schema)
    elif response_format.type == "json_object":
        guided_decoding_params = GuidedDecodingParams(json_object=True)
    elif response_format.type == "regex":
        if response_format.regex is None:
            raise ValueError(
                f"response_format.regex is required for response_format.type == {response_format.type!r}, but got None."
            )
        guided_decoding_params = GuidedDecodingParams(
            regex=response_format.regex)
    elif response_format.type == "ebnf":
        if response_format.ebnf is None:
            raise ValueError(
                f"response_format.ebnf is required for response_format.type == {response_format.type!r}, but got None."
            )
        guided_decoding_params = GuidedDecodingParams(
            grammar=response_format.ebnf)
    elif response_format.type == "structural_tag":
        guided_decoding_params = GuidedDecodingParams(
            structural_tag=response_format.model_dump_json(by_alias=True,
                                                           exclude_none=True))
    else:
        raise ValueError(f"Unsupported response format: {response_format.type}")

    if guided_decoding_params is None or reasoning_parser is None:
        return guided_decoding_params

    if guided_decoding_params.structural_tag is not None:
        return guided_decoding_params

    # Adapt guided_decoding_params for reasoning parser
    if guided_decoding_params.json is not None:
        content = {
            "type": "json_schema",
            "json_schema": guided_decoding_params.json
        }
    elif guided_decoding_params.json_object:
        content = {"type": "json_schema", "json_schema": {"type": "object"}}
    elif guided_decoding_params.regex is not None:
        content = {"type": "regex", "pattern": guided_decoding_params.regex}
    elif guided_decoding_params.grammar is not None:
        content = {"type": "grammar", "grammar": guided_decoding_params.grammar}

    extension_format = structured_output_format_for(reasoning_parser)
    if extension_format is not None:
        # A registered per-model serving extension owns the placement of the
        # constraint relative to this model's reasoning markup.
        stag_format = extension_format(content, chat_template_kwargs)
        if stag_format is None:
            return guided_decoding_params
    else:
        kwargs = chat_template_kwargs if isinstance(chat_template_kwargs,
                                                    dict) else None
        parser = ReasoningParserFactory.create_reasoning_parser(
            reasoning_parser, chat_template_kwargs=kwargs)
        vals = ((kwargs or {}).get("thinking"), (kwargs
                                                 or {}).get("enable_thinking"))
        starts_in_reasoning = getattr(parser, "reasoning_at_start", True)
        if isinstance(getattr(parser, "_parser", None),
                      IdentityReasoningParser):
            starts_in_reasoning = False
        if (any(v is False for v in vals) and not any(v is True for v in vals)
                and not starts_in_reasoning):
            return guided_decoding_params
        # Force thinking and then trigger user constraint
        stag_format = {
            "type":
            "sequence",
            "elements": [
                {
                    "type": "tag",
                    "begin": parser.reasoning_start,
                    "content": {
                        "type": "any_text"
                    },
                    "end": parser.reasoning_end,
                },
                content,
            ],
        }

    stag_format = ResponseFormat(type="structural_tag", format=stag_format)
    return GuidedDecodingParams(structural_tag=stag_format.model_dump_json(
        by_alias=True, exclude_none=True))


def _response_format_text_config_to_guided_decoding_params(
    text_format: Optional[ResponseFormatTextConfig],
    reasoning_parser: Optional[str] = None,
    chat_template_kwargs: Optional[Dict[str, Any]] = None,
) -> Optional[GuidedDecodingParams]:
    if text_format is None:
        return None

    resp_format = ResponseFormat(type=text_format.type,
                                 json_schema=getattr(text_format, "schema_",
                                                     None))
    return _response_format_to_guided_decoding_params(
        resp_format,
        reasoning_parser=reasoning_parser,
        chat_template_kwargs=chat_template_kwargs)


def _record_sampling_params_request_fields(
        request: OpenAIBaseModel, sampling_params: SamplingParams) -> None:
    """Preserve explicitly supplied fields across protocol defaulting."""
    sampling_params._set_request_provided_fields(
        field_name for field_name in request.model_fields_set
        if getattr(request, field_name, None) is not None)


class CompletionRequest(OpenAIBaseModel):
    kv_hints: Optional[KvHintsEnvelope] = Field(
        default=None,
        repr=False,
        description=
        "Prototype KV hint metadata; transported without executing actions.",
    )
    # Ordered by official OpenAI API documentation
    # https://platform.openai.com/docs/api-reference/completions/create
    model: str
    prompt: Optional[Union[List[int], List[List[int]], str, List[str]]] = None
    best_of: Optional[int] = None
    echo: Optional[bool] = False
    frequency_penalty: Optional[float] = 0.0
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: Optional[int] = None
    max_tokens: Optional[int] = None
    n: int = 1
    presence_penalty: Optional[float] = 0.0
    seed: Optional[int] = Field(default=None)
    stop: Optional[Union[str, List[str]]] = Field(default_factory=list)
    stream: Optional[bool] = False
    stream_options: Optional[StreamOptions] = None
    suffix: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    user: Optional[str] = None
    lora_request: Optional[LoRARequest] = None
    prompt_ignore_length: Optional[int] = 0

    # doc: begin-completion-sampling-params
    use_beam_search: bool = False
    top_k: int = 0
    top_p_min: float = 0.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    # Unset by default so the engine picks its own beam-search defaults, as it
    # does for requests coming through the Python API. Sending concrete values
    # here would put every served request on the length-normalized, exhaustive
    # beam-search path.
    length_penalty: Optional[float] = None
    early_stopping: Optional[EarlyStopping] = None
    stop_token_ids: Optional[List[int]] = Field(default_factory=list)
    include_stop_str_in_output: bool = False
    ignore_eos: bool = False
    min_tokens: int = 0
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]] = None
    return_context_logits: bool = False
    detokenize: bool = True
    thinking_token_budget: Optional[int] = None
    watermarking: Optional[bool] = Field(
        default=None,
        description=
        ("Whether to watermark the generated text. Takes effect only when the "
         "server is configured with `watermark_config`. None or true requests a "
         "watermark; false opts out when the server allows it."),
    )
    # doc: end-completion-sampling-params

    # doc: begin-completion-extra-params
    add_special_tokens: bool = Field(
        default=True,
        description=(
            "If true (the default), special tokens (e.g. BOS) will be added to "
            "the prompt."),
    )
    response_format: Optional[ResponseFormat] = Field(
        default=None,
        description=
        ("Similar to chat completion, this parameter specifies the format of output. "
         "{'type': 'text'}, {'type': 'json'}, {'type': 'json_object'}, {'type': 'regex'}, "
         "{'type': 'ebnf'}, {'type': 'structural_tag'} are supported."),
    )

    disaggregated_params: Optional[DisaggregatedParams] = Field(
        default=None,
        description=("Parameters for disaggregated serving"),
    )
    priority: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=
        ("Scheduling priority in [0.0, 1.0]; higher is served first. Only honored "
         "when the engine runs with scheduler_config.waiting_queue_policy=priority. "
         "If unset, the engine default (0.5) is used."),
    )
    conversation_params: Optional[ConversationParams] = Field(
        default=None,
        description=("Parameters for multi-turn conversation routing"),
    )
    prompt_embeds: Optional[Union[str, List[str]]] = Field(
        default=None,
        repr=False,
        description=(
            "Prompts given as precomputed input embeddings: each entry is a "
            "base64 torch.save of a [num_tokens, hidden_size] float16, "
            "bfloat16 or float32 tensor, one row per prompt position, equal to "
            "the output of the model's input embedding module. Served before "
            "any `prompt` entries. Requires the server flag "
            "--enable_prompt_embeds."),
    )

    # doc: end-completion-extra-params

    def to_sampling_params(
            self,
            vocab_size: Optional[int] = None,
            gather_generation_logits: bool = False,
            backend: Optional[str] = None,
            materialize_logit_bias: bool = True,
            external_engine: bool = False,
            sampled_token_logprobs_only: bool = False) -> SamplingParams:
        sampling_logprobs = None
        if self.logprobs:
            if backend == "pytorch" or gather_generation_logits:
                sampling_logprobs = self.logprobs
            elif self.logprobs > 1:
                raise ValueError(
                    "`logprobs` must be 1 or `gather_generation_logits` must be `True` to use `logprobs` > 1"
                )
        # Speculative decoding scores only the sampled token: `logprobs=1` then returns that logprob as a flat
        # float per token, without a top-1 alternative.
        simple_logprobs = (sampled_token_logprobs_only
                           and sampling_logprobs == 1
                           and not self.use_beam_search)
        if simple_logprobs:
            sampling_logprobs = 0

        # As in the OpenAI API, an echoed prompt reports its logprobs too, on
        # PyTorch, where context logits are available on demand.
        echo_prompt_logprobs = (self.echo and backend == "pytorch"
                                and sampling_logprobs is not None)
        # Not on disaggregated workers: a generation-only worker runs no
        # prefill, and a context-only worker's logprobs are dropped when its
        # response is handed to the generation worker, so computing them would
        # only cost it its KV cache reuse.
        is_disagg_worker = (self.disaggregated_params is not None
                            and self.disaggregated_params.request_type
                            in ("context_only", "generation_only"))
        if echo_prompt_logprobs and is_disagg_worker:
            logger.warning_once(
                "Echoed /v1/completions prompts get no prompt logprobs in "
                "disaggregated serving; only the generated tokens' logprobs "
                "are returned.",
                key="completion_echo_prompt_logprobs_disaggregated")
            echo_prompt_logprobs = False
        # Nor from an external engine (trtllm.engine.v1): whether it returns
        # prompt logprobs, and for the whole prompt, depends on the
        # capabilities it declares, and a request beyond them fails.
        if echo_prompt_logprobs and external_engine:
            logger.warning_once(
                "Echoed /v1/completions prompts get no prompt logprobs from an "
                "external engine; only the generated tokens' logprobs are "
                "returned.",
                key="completion_echo_prompt_logprobs_external_engine")
            echo_prompt_logprobs = False
        sampling_params = SamplingParams(
            best_of=self.best_of,
            frequency_penalty=self.frequency_penalty,
            logprobs=sampling_logprobs,
            prompt_logprobs=(sampling_logprobs
                             if echo_prompt_logprobs else None),
            logprobs_simple_format=simple_logprobs,
            max_tokens=self.max_tokens,
            n=self.n,
            presence_penalty=self.presence_penalty,
            seed=self.seed,
            stop=self.stop,
            temperature=(self.temperature
                         if self.temperature is not None else 1.0),
            top_p=(self.top_p if self.top_p is not None else 1.0),
            prompt_ignore_length=self.prompt_ignore_length,

            # completion-sampling-params
            use_beam_search=self.use_beam_search,
            top_k=self.top_k,
            top_p_min=self.top_p_min if self.top_p_min > 0 else None,
            min_p=self.min_p,
            repetition_penalty=self.repetition_penalty,
            length_penalty=self.length_penalty,
            early_stopping=_early_stopping_to_int(self.early_stopping),
            stop_token_ids=self.stop_token_ids,
            include_stop_str_in_output=self.include_stop_str_in_output,
            ignore_eos=self.ignore_eos,
            min_tokens=self.min_tokens,
            skip_special_tokens=self.skip_special_tokens,
            spaces_between_special_tokens=self.spaces_between_special_tokens,
            truncate_prompt_tokens=self.truncate_prompt_tokens,
            return_context_logits=self.return_context_logits,
            guided_decoding=_response_format_to_guided_decoding_params(
                self.response_format),
            detokenize=self.detokenize,
            thinking_token_budget=self.thinking_token_budget,
            watermarking=self.watermarking,

            # logits_bias
            embedding_bias=_logit_bias_to_embedding_bias(
                self.logit_bias, vocab_size, materialize_logit_bias),

            # completion-extra-params
            add_special_tokens=self.add_special_tokens,
        )
        _record_sampling_params_request_fields(self, sampling_params)
        return sampling_params

    @model_validator(mode="before")
    @classmethod
    def check_logprobs(cls, data):
        check_logprobs_limit("logprobs", data.get("logprobs"))
        return data

    @field_validator("thinking_token_budget", mode="before")
    @classmethod
    def check_thinking_token_budget(cls, value):
        return validate_thinking_token_budget(value)

    @model_validator(mode="before")
    @classmethod
    def validate_stream_options(cls, data):
        if data.get("stream_options") and not data.get("stream"):
            raise ValueError(
                "Stream options can only be defined when stream is true.")
        return data

    @model_validator(mode="before")
    @classmethod
    def check_suffix(cls, data):
        if data.get("suffix"):
            raise ValueError("suffix is not supported")
        return data

    @model_validator(mode="after")
    def check_prompt_embeds(self) -> "CompletionRequest":
        """Require a prompt and reject options that need prompt text."""
        if self.prompt is None and self.prompt_embeds is None:
            raise ValueError("Either 'prompt' or 'prompt_embeds' is required.")
        if self.prompt_embeds is None:
            return self
        if isinstance(self.prompt_embeds, list) and not self.prompt_embeds:
            raise ValueError("'prompt_embeds' must not be empty.")
        if self.echo:
            raise ValueError("echo is not supported with prompt_embeds.")
        if self.truncate_prompt_tokens is not None:
            raise ValueError(
                "truncate_prompt_tokens is not supported with prompt_embeds.")
        return self


class FunctionCall(OpenAIBaseModel):
    name: str
    arguments: str


class DeltaFunctionCall(OpenAIBaseModel):
    name: Optional[str] = None
    arguments: Optional[str] = None


class ToolCall(OpenAIBaseModel):
    id: str = Field(
        default_factory=lambda: f"chatcmpl-tool-{str(uuid.uuid4().hex)}")
    type: Literal["function"] = "function"
    function: FunctionCall


class DeltaToolCall(OpenAIBaseModel):
    id: Optional[str] = None
    type: Literal["function"] = "function"
    index: int
    function: Optional[DeltaFunctionCall] = None


class ChatMessage(OpenAIBaseModel):
    role: str
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    reasoning: Optional[str] = None
    tool_calls: List[ToolCall] = Field(default_factory=list)


class ChatCompletionLogProb(OpenAIBaseModel):
    token: str
    logprob: float = -9999.0
    bytes: Optional[List[int]] = None


class ChatCompletionLogProbsContent(ChatCompletionLogProb):
    top_logprobs: Optional[List[ChatCompletionLogProb]] = None


class CustomChatCompletionContentPartParam(TypedDict, total=False):
    __pydantic_config__ = ConfigDict(extra="allow")  # type: ignore

    type: Required[str]
    """The type of the content part."""


ChatCompletionContentPartParam = Union[OpenAIChatCompletionContentPartParam,
                                       CustomChatCompletionContentPartParam]


class CustomChatCompletionMessageParam(TypedDict, total=False):
    """Enables custom roles in the Chat Completion API."""

    # This is so custom fields not in any of the `ChatCompletionMessage<XYZ>Param` defined by OpenAI
    # are still allowed.
    # Examples include: assistant messages with `reasoning` / `reasoning_content`.
    __pydantic_config__ = ConfigDict(extra="allow")  # type: ignore

    role: Required[str]
    """The role of the message's author."""

    content: Union[str, List[ChatCompletionContentPartParam], None]
    """The contents of the message."""

    name: str
    """An optional name for the participant.

    Provides the model information to differentiate between participants of the
    same role.
    """


class ReasoningAssistantMessage(ChatCompletionAssistantMessageParam):
    """Assistant message that includes reasoning tokens."""
    reasoning: Optional[str]
    # NOTE: some older benchmarks and chat templates assume the below, which has been deprecated
    # in other inference frameworks in favor of the above `reasoning` field.
    reasoning_content: Optional[str]


class DynamicToolsSystemMessageParam(TypedDict, total=False):
    """System message carrying message-level (dynamic) tool declarations.

    Kimi-style templates render such messages as an in-conversation tool
    declare block. Must come first in `ChatCompletionMessageParam`: the
    stock OpenAI system-message TypedDict otherwise wins smart-union scoring
    and silently drops the `tools` key.
    """
    __pydantic_config__ = ConfigDict(extra="allow")  # type: ignore

    role: Required[Literal["system"]]
    tools: Required[List[dict]]
    content: Union[str, List[ChatCompletionContentPartParam], None]
    name: str


ChatCompletionMessageParam = Union[DynamicToolsSystemMessageParam,
                                   OpenAIChatCompletionMessageParam,
                                   CustomChatCompletionMessageParam,
                                   ReasoningAssistantMessage]


class ChatCompletionLogProbs(OpenAIBaseModel):
    content: Optional[List[ChatCompletionLogProbsContent]] = None


class ChatCompletionResponseChoice(_OmitsAbsentSpecDecodeStats):
    index: int
    message: ChatMessage
    logprobs: Optional[ChatCompletionLogProbs] = None
    finish_reason: Optional[str] = None
    stop_reason: Optional[Union[int, str]] = None
    # TODO: progressivly add more info like input_ids, specific_token_ids, mrope, mm_hashes, etc
    # TODO: and use a JSON-safe handle to refer to the server-side output
    mm_embedding_handle: Optional[Dict[str, Any]] = None

    # Ids of the generated tokens. RL rollouts need exactly what the engine
    # sampled -- re-tokenizing the decoded text is lossy -- and these models are
    # extra="forbid", so without a declared field the ids cannot survive the
    # disaggregated server's re-validation of a worker's response.
    token_ids: Optional[List[int]] = None

    disaggregated_params: Optional[DisaggregatedParams] = Field(default=None)
    avg_decoded_tokens_per_iter: Optional[float] = Field(default=None)
    speculative_decoding: Optional[SpeculativeDecodingStats] = Field(
        default=None)


class ChatCompletionResponse(OpenAIBaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{str(uuid.uuid4().hex)}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: UsageInfo
    # Add prompt_tokens_ids to the response to remove the tokenization
    # in the generation server in disaggreated serving
    prompt_token_ids: Optional[List[int]] = None
    # base64 int32 buffer alternative to prompt_token_ids; set by the context
    # worker so the orchestrator can relay a string instead of the int list.
    prompt_token_ids_b64: Optional[str] = None


class DeltaMessage(OpenAIBaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    # For GPT-OSS style reasoning
    reasoning: Optional[str] = None
    tool_calls: Optional[List[DeltaToolCall]] = None


class ChatCompletionResponseStreamChoice(_OmitsAbsentSpecDecodeStats):
    index: int
    delta: DeltaMessage
    logprobs: Optional[ChatCompletionLogProbs] = None
    finish_reason: Optional[str] = None
    stop_reason: Optional[Union[int, str]] = None
    avg_decoded_tokens_per_iter: Optional[float] = Field(default=None)
    speculative_decoding: Optional[SpeculativeDecodingStats] = Field(
        default=None)


class ChatCompletionStreamResponse(OpenAIBaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{str(uuid.uuid4().hex)}")
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = Field(default=None)


# Maximum total number of `enum` values across all properties of one tool
# function's parameters schema. Mirrors the cap reference OpenAI-compatible
# platforms enforce; unbounded enums also inflate the guided-decoding
# grammar compiled for strict tool calls.
TOOL_PARAM_MAX_ENUM_VALUES = 1000

# JSON Schema keywords whose value is instance data rather than a subschema.
# An `enum` key nested inside these is a value (e.g. a default that happens to
# be `{"enum": [...]}`), not an enum constraint, so it must not count.
_SCHEMA_INSTANCE_KEYWORDS = frozenset({"default", "const", "examples"})
# JSON Schema keywords whose value is a map of {name: subschema}. The names are
# user-controlled (a property can be literally named `default` or `enum`), so
# recurse into the values as subschemas without treating the names as keywords.
_SCHEMA_MAP_KEYWORDS = frozenset({
    "properties", "patternProperties", "$defs", "definitions",
    "dependentSchemas"
})


def _count_schema_enum_values(schema: Any) -> int:
    """Recursively count `enum` *constraint* entries in a JSON-schema fragment.

    Only `enum` keywords in schema positions are counted. `enum` keys that are
    instance data -- nested under `default`/`const`/`examples`, or the name of a
    property -- are ignored, so a valid schema is not rejected for values that
    are not enum constraints.
    """
    count = 0
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "enum" and isinstance(value, list):
                count += len(value)
            elif key in _SCHEMA_INSTANCE_KEYWORDS:
                continue
            elif key in _SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
                for subschema in value.values():
                    count += _count_schema_enum_values(subschema)
            else:
                count += _count_schema_enum_values(value)
    elif isinstance(schema, list):
        for item in schema:
            count += _count_schema_enum_values(item)
    return count


class FunctionDefinition(OpenAIBaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    strict: Optional[bool] = None

    @model_validator(mode="after")
    def check_enum_value_cap(self):
        if self.parameters is not None:
            num_enum_values = _count_schema_enum_values(self.parameters)
            if num_enum_values > TOOL_PARAM_MAX_ENUM_VALUES:
                # The name is left out: it is client text of any length, and
                # the error's location already identifies the tool.
                raise ValueError(
                    f"tool function declares {num_enum_values} "
                    f"enum values across its parameters schema; the maximum "
                    f"is {TOOL_PARAM_MAX_ENUM_VALUES}.")
        return self


class ChatCompletionToolsParam(OpenAIBaseModel):
    type: Literal["function"] = "function"
    function: FunctionDefinition


class NamespacedFunctionToolParam(ChatCompletionToolsParam):
    """A tool that a Responses request declared inside a namespace.

    ``function`` is what a chat template without namespaces is given: the
    tool as a function named ``<namespace>.<name>``. That is all a dump
    carries. The declaration itself is kept beside it, out of every dump, for
    a model whose renderer reads namespaces (``ServingExtension.serialize_tool``).
    """

    namespace: str = Field(exclude=True)
    namespace_description: Optional[str] = Field(default=None, exclude=True)
    declared_name: str = Field(exclude=True)
    declared_description: Optional[str] = Field(default=None, exclude=True)


class ChatCompletionNamedFunction(OpenAIBaseModel):
    name: str


class ChatCompletionNamedToolChoiceParam(OpenAIBaseModel):
    function: ChatCompletionNamedFunction
    type: Literal["function"] = "function"


class ChatCompletionThinkingParam(OpenAIBaseModel):
    """Kimi/Moonshot `thinking` extension controlling reasoning output.

    `keep` is fixed to `"all"` when thinking is enabled and ignored when
    disabled; `effort` is only meaningful when enabled. An explicit
    `effort` wins over a request-level `reasoning_effort`, which applies
    only when `effort` is absent (and never for a disabled request).
    """
    type: Literal["enabled", "disabled"] = "enabled"
    keep: Optional[Literal["all"]] = None
    effort: Optional[Literal["low", "high", "max"]] = None


class ChatCompletionRequest(OpenAIBaseModel):
    kv_hints: Optional[KvHintsEnvelope] = Field(
        default=None,
        repr=False,
        description=
        "Prototype KV hint metadata; transported without executing actions.",
    )
    # Ordered by official OpenAI API documentation
    # https://platform.openai.com/docs/api-reference/chat/create
    messages: List[ChatCompletionMessageParam]
    # Add prompt_tokens_ids to the request to remove the tokenization
    # in the generation server in disaggreated serving
    prompt_token_ids: Optional[List[int]] = None
    # base64 int32 buffer relayed by the orchestrator from the ctx response;
    # decoded back to prompt_token_ids on the generation worker. Not for clients.
    prompt_token_ids_b64: Optional[str] = None
    model: str
    frequency_penalty: Optional[float] = 0.0
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: Optional[bool] = False
    top_logprobs: Optional[int] = 0
    max_completion_tokens: Optional[int] = Field(default=None,
                                                 validation_alias='max_tokens')
    n: int = 1
    presence_penalty: Optional[float] = 0.0
    response_format: Optional[ResponseFormat] = None
    seed: Optional[int] = Field(None)
    service_tier: Optional[Literal["auto", "default", "flex", "scale",
                                   "priority", "fast"]] = Field(
                                       default=None,
                                       description=(
                                           "Accepted for OpenAI compatibility "
                                           "and ignored: the server has no "
                                           "service tiers. Scheduling priority "
                                           "is the separate `priority` field."))
    stop: Optional[Union[str, List[str]]] = Field(default_factory=list)
    # Standard OpenAI field, accepted for compatibility and otherwise ignored:
    # the server keeps no copy of a chat completion, so there is nothing to
    # store or to leave unstored.
    store: Optional[bool] = None
    stream: Optional[bool] = False
    stream_options: Optional[StreamOptions] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    tools: Optional[List[ChatCompletionToolsParam]] = None
    tool_choice: Optional[Union[Literal["none", "auto", "required"],
                                ChatCompletionNamedToolChoiceParam]] = "none"
    # Standard OpenAI field. `false` ends generation after the first tool
    # call when the tool-call format has a text that ends one call
    # (BaseToolParser.single_call_stops) and the request has no stops of its
    # own that are left out of the output; otherwise it is accepted but not
    # enforced.
    parallel_tool_calls: Optional[bool] = None
    user: Optional[str] = None
    reasoning_effort: Optional[ReasoningEffort | Literal[
        "minimal", "low", "medium", "high", "xhigh", "max", "none"]] = Field(
            default=ReasoningEffort.LOW,
            description=(
                "The level of reasoning effort to use. Controls how much "
                "reasoning is shown in the model's response. Options: "
                "'low', 'medium', 'high' (harmony/gpt-oss), 'max' and "
                "'none' for models with Kimi-style thinking control, plus "
                "'minimal' and 'xhigh' for models whose chat template "
                "supports the extended effort scale."),
        )
    # Kimi/Moonshot extension: structured control of reasoning output. The
    # serving layer maps it into the chat-template kwargs for models whose
    # template understands it (e.g. kimi_k3); other models ignore it.
    thinking: Optional[ChatCompletionThinkingParam] = None
    thinking_token_budget: Optional[int] = None
    watermarking: Optional[bool] = Field(
        default=None,
        description=
        ("Whether to watermark the generated text. Takes effect only when the "
         "server is configured with `watermark_config`. None or true requests a "
         "watermark; false opts out when the server allows it."),
    )
    prompt_ignore_length: Optional[int] = 0
    # Match Codex CLI's string-map contract; widen only for a client that needs
    # other value types, even though the metadata is otherwise ignored.
    client_metadata: Optional[Dict[str, str]] = Field(
        default=None,
        description=("Not an OpenAI field: opaque per-request metadata that "
                     "agent clients attach, a map of strings to strings. "
                     "Accepted and ignored."))

    # doc: begin-chat-completion-sampling-params
    best_of: Optional[int] = None
    use_beam_search: bool = False
    top_k: int = 0
    top_p_min: float = 0.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    # Unset by default so the engine picks its own beam-search defaults, as it
    # does for requests coming through the Python API. Sending concrete values
    # here would put every served request on the length-normalized, exhaustive
    # beam-search path.
    length_penalty: Optional[float] = None
    early_stopping: Optional[EarlyStopping] = None
    stop_token_ids: Optional[List[int]] = Field(default_factory=list)
    include_stop_str_in_output: bool = False
    ignore_eos: bool = False
    min_tokens: int = 0
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]] = None
    lora_request: Optional[LoRARequest] = None
    # doc: end-chat-completion-sampling-params

    # doc: begin-chat-completion-extra-params
    echo: bool = Field(
        default=False,
        description=(
            "If true, the new message will be prepended with the last message "
            "if they belong to the same role."),
    )
    add_generation_prompt: bool = Field(
        default=True,
        description=
        ("If true, the generation prompt will be added to the chat template. "
         "This is a parameter used by chat template in tokenizer config of the "
         "model."),
    )
    continue_final_message: bool = Field(
        default=False,
        description="Continue the final assistant message without closing it. "
        "Cannot be combined with add_generation_prompt.",
    )
    add_special_tokens: bool = Field(
        default=False,
        description=(
            "If true, special tokens (e.g. BOS) will be added to the prompt "
            "on top of what is added by the chat template. "
            "For most models, the chat template takes care of adding the "
            "special tokens so this should be set to false (as is the "
            "default)."),
    )
    documents: Optional[List[Dict[str, str]]] = Field(
        default=None,
        description=
        ("A list of dicts representing documents that will be accessible to "
         "the model if it is performing RAG (retrieval-augmented generation)."
         " If the template does not support RAG, this argument will have no "
         "effect. We recommend that each document should be a dict containing "
         "\"title\" and \"text\" keys."),
    )
    chat_template: Optional[str] = Field(
        default=None,
        description=(
            "A Jinja template to use for this conversion. "
            "If this is not passed, the model's default chat template will be "
            "used instead."),
    )
    chat_template_kwargs: Optional[Dict[str, Any]] = Field(
        default=None,
        description=("Additional kwargs to pass to the template renderer. "
                     "Will be accessible by the chat template."),
    )
    injected_chat_template_kwargs: Optional[List[str]] = Field(
        default=None,
        description=(
            "Server-populated. Keys of `chat_template_kwargs` that the server "
            "derived from API-level fields (for example the Anthropic "
            "`thinking` and `context_management` controls) rather than the "
            "caller. The unused-kwargs guard exempts them, since the caller "
            "cannot remove a control the server added. Relayed with the "
            "request so a disaggregated worker rendering the prompt applies "
            "the same exemption."),
    )

    media_io_kwargs: Optional[Dict[MediaModality, Dict[str, Any]]] = Field(
        default=None,
        description=(
            "Per-request override for the server's `--media_io_kwargs`. "
            "Shape: `{modality: {kwarg: value}}` with modality in "
            "{\"image\", \"video\", \"audio\"}; unknown modality keys are "
            "rejected. The keys `format` and `device` are unsupported. "
            "Per modality, request kwargs are shallow-merged "
            "onto the server defaults (request wins per key). For "
            "`video`, overriding only one of `fps`/`num_frames` drops "
            "the other from the server default so the loader's built-in "
            "is used. "
            "Example: `{\"video\": {\"num_frames\": 32}}`."),
    )

    disaggregated_params: Optional[DisaggregatedParams] = Field(
        default=None,
        description=("Parameters for disaggregated serving"),
    )
    conversation_params: Optional[ConversationParams] = Field(
        default=None,
        description=("Parameters for multi-turn conversation routing"),
    )

    cache_salt: Optional[str] = Field(
        default=None,
        description=
        ("If specified, KV cache will be salted with the provided string "
         "to limit the kv cache reuse on with the requests having the same string."
         ))
    priority: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=
        ("Scheduling priority in [0.0, 1.0]; higher is served first. Only honored "
         "when the engine runs with scheduler_config.waiting_queue_policy=priority. "
         "If unset, the engine default (0.5) is used."),
    )

    agent_hierarchy: Optional[AgentHierarchy] = Field(
        default=None, description="Agent hierarchy ")

    mm_processor_kwargs: Optional[Dict[str, Any]] = Field(
        default=None,
        description=
        "Per-request kwargs forwarded to the multimodal HF processor (e.g. num_frames for video models).",
    )

    # doc: end-chat-completion-extra-params

    def to_sampling_params(
            self,
            vocab_size: Optional[int] = None,
            gather_generation_logits: bool = False,
            reasoning_parser: Optional[str] = None,
            backend: Optional[str] = None,
            materialize_logit_bias: bool = True,
            sampled_token_logprobs_only: bool = False) -> SamplingParams:
        validate_tools_for(reasoning_parser, self.tools)
        sampling_logprobs = None
        if self.logprobs:
            logprobs = 1 if not self.top_logprobs else self.top_logprobs
            if backend == "pytorch" or gather_generation_logits:
                sampling_logprobs = logprobs
            elif self.top_logprobs:
                raise ValueError(
                    "`gather_generation_logits` must be `True` to use `top_logprobs`"
                )
        # Speculative decoding scores only the sampled token, which is all a request without `top_logprobs` shows.
        simple_logprobs = (sampled_token_logprobs_only
                           and sampling_logprobs is not None
                           and not self.top_logprobs
                           and not self.use_beam_search)
        if simple_logprobs:
            sampling_logprobs = 0

        sampling_params = SamplingParams(
            frequency_penalty=self.frequency_penalty,
            logprobs=sampling_logprobs,
            logprobs_simple_format=simple_logprobs,
            max_tokens=self.max_completion_tokens,
            n=self.n,
            presence_penalty=self.presence_penalty,
            seed=self.seed,
            stop=self.stop,
            temperature=(self.temperature
                         if self.temperature is not None else 1.0),
            prompt_ignore_length=self.prompt_ignore_length,

            # chat-completion-sampling-params
            best_of=self.best_of,
            use_beam_search=self.use_beam_search,
            top_k=self.top_k,
            top_p=(self.top_p if self.top_p is not None else 1.0),
            top_p_min=self.top_p_min if self.top_p_min > 0 else None,
            min_p=self.min_p,
            repetition_penalty=self.repetition_penalty,
            length_penalty=self.length_penalty,
            early_stopping=_early_stopping_to_int(self.early_stopping),
            stop_token_ids=self.stop_token_ids,
            include_stop_str_in_output=self.include_stop_str_in_output,
            ignore_eos=self.ignore_eos,
            min_tokens=self.min_tokens,
            skip_special_tokens=self.skip_special_tokens,
            spaces_between_special_tokens=self.spaces_between_special_tokens,
            truncate_prompt_tokens=self.truncate_prompt_tokens,
            guided_decoding=_response_format_to_guided_decoding_params(
                self.response_format,
                reasoning_parser=reasoning_parser,
                chat_template_kwargs=self.chat_template_kwargs),
            thinking_token_budget=self.thinking_token_budget,
            watermarking=self.watermarking,

            # logits_bias
            embedding_bias=_logit_bias_to_embedding_bias(
                self.logit_bias, vocab_size, materialize_logit_bias),

            # chat-completion-extra-params
            add_special_tokens=self.add_special_tokens,
        )
        _record_sampling_params_request_fields(self, sampling_params)
        return sampling_params

    @field_validator("media_io_kwargs")
    @classmethod
    def _check_media_io_kwargs(cls, value):
        _validate_media_io_kwargs(value)
        return value

    @model_validator(mode='before')
    @classmethod
    def validate_stream_options(cls, values):
        if (values.get('stream_options') is not None
                and not values.get('stream')):
            raise ValueError("stream_options can only be set if stream is true")
        return values

    @model_validator(mode="before")
    @classmethod
    def check_tool_choice(cls, data):
        if not isinstance(data, dict):
            return data
        has_dynamic_tools = any(
            isinstance(msg, dict) and msg.get("role") == "system"
            and msg.get("tools") for msg in data.get("messages") or [])
        if "tool_choice" not in data and (data.get("tools")
                                          or has_dynamic_tools):
            data["tool_choice"] = "auto"
        # "none" and "auto" are meaningful without tools. "required" needs a
        # non-empty tool set — request-level or message-level (dynamic)
        # tools both count. A named function must be a request-level tool.
        if "tool_choice" in data and data["tool_choice"] not in ("none",
                                                                 "auto"):
            satisfied = data.get("tools") or (data["tool_choice"] == "required"
                                              and has_dynamic_tools)
            if not satisfied:
                raise ValueError(
                    "When using `tool_choice`, `tools` must be set.")
        return data

    @model_validator(mode="after")
    def check_continue_final_message(self):
        if "continue_final_message" in self.model_fields_set:
            if self.continue_final_message and self.add_generation_prompt:
                raise ValueError(
                    "Cannot set both add_generation_prompt and continue_final_message to True."
                )
            self.chat_template_kwargs = {
                **(self.chat_template_kwargs or {}),
                "continue_final_message":
                self.continue_final_message,
            }
        return self

    @model_validator(mode="before")
    @classmethod
    def check_message_tools_role(cls, data):
        """Message-level tool declarations ride on system messages only.

        Union validation strips unknown keys from non-system messages, so
        this raw-payload validator is the only layer that can reject the
        misuse loudly instead of silently dropping the client's tools. The
        rest of the dynamic-tools contract is model-specific and validated
        in the serving layer (kimi_k3 only).
        """
        if not isinstance(data, dict):
            return data
        for message in data.get("messages") or []:
            if (isinstance(message, dict) and message.get("tools") is not None
                    and message.get("role") != "system"):
                raise ValueError(
                    "Message-level `tools` are only allowed on system "
                    "messages.")
        return data

    @model_validator(mode="before")
    @classmethod
    def check_logprobs(cls, data):
        if (top_logprobs := data.get("top_logprobs")) is not None:
            check_logprobs_limit("top_logprobs", top_logprobs)
            if top_logprobs > 0 and not data.get("logprobs"):
                raise ValueError(
                    "logprobs must be true when using top_logprobs")
        return data

    @field_validator("thinking_token_budget", mode="before")
    @classmethod
    def check_thinking_token_budget(cls, value):
        return validate_thinking_token_budget(value)

    @model_validator(mode="before")
    @classmethod
    def check_suffix(cls, data):
        if data.get("suffix"):
            raise ValueError("suffix is not supported")
        return data

    @field_validator("cache_salt")
    @classmethod
    def check_cache_salt_support(cls, v):
        if v is not None:
            if not isinstance(v, str) or not v.strip():
                raise ValueError(
                    "Parameter 'cache_salt' must be a non-empty string if provided."
                )
        return v


class KVCacheTruncateRequest(OpenAIBaseModel):
    model: str
    messages: List[ChatCompletionMessageParam] = []
    messages_to_retain: List[ChatCompletionMessageParam] = []
    tools: Optional[List[ChatCompletionToolsParam]] = None
    add_generation_prompt: Optional[bool] = True
    documents: Optional[list] = None
    chat_template: Optional[str] = None
    chat_template_kwargs: Optional[dict] = None
    reasoning_effort: Optional[str] = None
    tool_choice: Optional[str] = None


class KVCacheTruncateTokensRequest(OpenAIBaseModel):
    """Token-level analog of :class:`KVCacheTruncateRequest`.

    Posted to the ``/_control/kv_cache/truncate_tokens`` endpoint. Bypasses
    the chat-template tokenization path entirely: callers (e.g.
    trace replay) that already operate on raw token ids hand the server a
    batch of full token-id sequences plus the prefix length to retain for
    each, and the server trims the corresponding KV-cache blocks in the
    radix tree. Each ``prefixes[i]`` becomes one
    :class:`tensorrt_llm.executor.request.TruncateKVCacheRequest` on the
    executor's KV-cache control queue, so one batched HTTP request fans out
    into N atomic per-prefix radix-tree mutations while paying a single
    network round-trip.

    Fields:
        model: Target model name. Accepted for router compatibility but
            ignored -- the server uses its own loaded model.
        prefixes: Batch of full token-id sequences. Each entry is one
            cached prefix whose KV-cache blocks should be truncated.
        num_tokens_to_keep: Per-prefix number of leading tokens to retain,
            parallel to ``prefixes`` (``num_tokens_to_keep[i]`` applies to
            ``prefixes[i]``). Blocks beyond this length are dropped from the
            radix tree.
    """

    model: Optional[str] = None
    prefixes: List[List[int]]
    num_tokens_to_keep: List[int]


# The trailing dict keeps a client's own item types from failing the request
# outright. Codex multi-agent sessions carry "agent_message" items, which no
# SDK model describes; without a permissive member the union rejects the whole
# input and every request from a spawned agent comes back 422, so agent
# collaboration cannot work at all. Known shapes still match their typed
# member first; see _response_output_item_to_chat_completion_message for how
# an unrecognised item is replayed.
ResponseInputOutputItem: TypeAlias = Union[ResponseInputItemParam,
                                           ResponseReasoningItem,
                                           ResponseFunctionToolCall, dict[str,
                                                                          Any]]

# Roles whose message items map to EasyInputMessageParam / Message, both of
# which forbid ``id``. An assistant message maps to ResponseOutputMessageParam
# instead, which *requires* ``id`` and ``status`` - stripping ``id`` there
# leaves the item matching no variant of the input union, so a conversation
# breaks as soon as it carries one assistant turn.
#
# Module level on purpose: pydantic turns a leading-underscore class attribute
# into a ModelPrivateAttr, so referring to it from a validator would raise
# "argument of type 'ModelPrivateAttr' is not iterable" at request time.
_ID_STRIPPED_ROLES = ("user", "system", "developer")


def _drop_explicit_nulls(value, _depth=0):
    """Recursively drop dict keys whose value is an explicit ``null``.

    On the OpenAI wire an unset optional field is omitted, so an explicit
    ``null`` carries no information — but the vendored Responses item types
    validate ``null`` differently from omitted and reject it. Dropping
    null-valued keys restores the omit-unset wire shape for clients that
    serialize every unset optional as ``null`` (litellm among them).
    """
    if _depth > 12:
        return value
    if isinstance(value, dict):
        return {
            k: _drop_explicit_nulls(v, _depth + 1)
            for k, v in value.items() if v is not None
        }
    if isinstance(value, list):
        return [_drop_explicit_nulls(v, _depth + 1) for v in value]
    return value


def _materialize_validator_iterators(value, _depth=0):
    """Recursively replace pydantic ValidatorIterator objects with lists.

    Matched by type name rather than by import: the class lives in the
    pydantic_core extension module and is not part of its public API.
    """
    if _depth > 12:
        return value
    if type(value).__name__ == "ValidatorIterator":
        return [_materialize_validator_iterators(v, _depth + 1) for v in value]
    if isinstance(value, dict):
        for key, item in value.items():
            value[key] = _materialize_validator_iterators(item, _depth + 1)
        return value
    if isinstance(value, list):
        return [_materialize_validator_iterators(v, _depth + 1) for v in value]
    return value


class ResponsesRequest(OpenAIBaseModel):
    kv_hints: Optional[KvHintsEnvelope] = Field(
        default=None,
        repr=False,
        description=
        "Prototype KV hint metadata; transported without executing actions.",
    )
    # Ordered by official OpenAI API documentation
    # https://platform.openai.com/docs/api-reference/responses/create
    #
    # Unlike the rest of the OpenAI models this one accepts unknown fields.
    # Real Responses API clients attach evolving telemetry and routing keys -
    # Codex CLI sends client_metadata and prompt_cache_key, for instance - and
    # rejecting the whole request over a field the server would ignore anyway
    # makes those clients unusable for no benefit.
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    background: Optional[bool] = False
    include: Optional[list[
        Literal[
            "code_interpreter_call.outputs",
            "computer_call_output.output.image_url",
            "file_search_call.results",
            "message.input_image.image_url",
            "message.output_text.logprobs",
            "reasoning.encrypted_content",
        ],
    ]] = None
    input: Union[str, list[ResponseInputOutputItem]]
    instructions: Optional[str] = None

    @field_validator("input", mode="before")
    @classmethod
    def _drop_unsupported_input_item_keys(cls, value):
        """Strip per-item keys the vendored Responses item types reject.

        Clients echo back items exactly as the server emitted them, so input
        message items arrive carrying the ``id`` the server assigned, which
        ``EasyInputMessageParam`` / ``Message`` forbid. That fails the whole
        request over a field with no prompt content.

        Assistant messages and tool-call items keep their ids: the former
        needs it to validate, the latter uses it to pair calls with results.
        """
        if not isinstance(value, list):
            return value

        # Must run before the per-item shaping below: the item types reject
        # explicit nulls that mean "unset" (see _drop_explicit_nulls).
        value = [_drop_explicit_nulls(item) for item in value]

        def _with_annotations(part):
            """output_text requires annotations; clients often omit it."""
            if (isinstance(part, dict) and part.get("type") == "output_text"
                    and "annotations" not in part):
                return {**part, "annotations": []}
            return part

        cleaned = []
        for item in value:
            # A client may send a bare content part as a top-level item, not
            # only nested inside a message.
            item = _with_annotations(item)
            if isinstance(item, dict) and item.get("type") in (None, "message"):
                role = item.get("role")
                if "id" in item and role in _ID_STRIPPED_ROLES:
                    item = {k: v for k, v in item.items() if k != "id"}
                elif role == "assistant":
                    # ResponseOutputMessageParam requires status, and each
                    # output_text part requires annotations. Clients rebuild an
                    # assistant turn from the streamed deltas rather than from
                    # the server's content-part objects, so both routinely
                    # arrive absent and fail the whole request. Default them
                    # rather than reject a conversation over fields that carry
                    # no prompt content.
                    item = dict(item)
                    item.setdefault("status", "completed")
                    content = item.get("content")
                    if isinstance(content, list):
                        item["content"] = [
                            {
                                **part, "annotations": part.get(
                                    "annotations", [])
                            } if isinstance(part, dict)
                            and part.get("type") == "output_text" else part
                            for part in content
                        ]
            cleaned.append(item)
        return cleaned

    @field_validator("input", mode="after")
    @classmethod
    def _materialize_lazy_item_content(cls, value):
        """Force lazily-validated sequences anywhere in ``input`` into lists.

        Several vendored Responses item types declare sequence fields as
        ``Iterable[...]`` - ``ResponseOutputMessageParam.content`` and
        ``ResponseOutputTextParam.annotations`` among them - and pydantic
        validates an Iterable lazily into a ``ValidatorIterator``. That object
        cannot be pickled, so a request carrying structured input dies with

            cannot pickle 'pydantic_core._pydantic_core.ValidatorIterator'

        the moment it is handed to a postprocess worker. It is also
        single-consumption, so even with workers disabled anything that reads
        the field twice sees an empty sequence the second time.

        The walk has to be recursive: the lazy fields are nested inside items,
        e.g. input[1].content[0].annotations.
        """
        return _materialize_validator_iterators(value)

    max_output_tokens: Optional[int] = None
    max_tool_calls: Optional[int] = None
    metadata: Optional[Metadata] = None
    model: str
    # True unless the request says otherwise, as in the OpenAI API.
    parallel_tool_calls: Optional[bool] = True
    previous_response_id: Optional[str] = None
    prompt: Optional[ResponsePrompt] = None
    reasoning: Optional[Reasoning] = None
    thinking_token_budget: Optional[int] = None
    service_tier: Literal["auto", "default", "flex", "scale",
                          "priority"] = "auto"
    store: Optional[bool] = True
    stream: Optional[bool] = False
    temperature: Optional[float] = None
    text: Optional[ResponseTextConfig] = None
    tool_choice: ToolChoice = "auto"
    tools: list[Tool] = Field(default_factory=list)
    top_logprobs: Optional[int] = 0
    top_p: Optional[float] = None
    truncation: Optional[Literal["auto", "disabled"]] = "disabled"
    user: Optional[str] = None

    request_id: str = Field(
        default_factory=lambda: f"resp_{str(uuid.uuid4().hex)}",
        description=(
            "The request_id related to this request. If the caller does "
            "not set it, a random_uuid will be generated. This id is used "
            "through out the inference process and return in response."),
    )

    # doc: begin-responses-extra-params
    # TensorRT-LLM extensions carrying the disaggregated-serving handoff between
    # the orchestrator and the workers; clients do not set them.
    disaggregated_params: Optional[DisaggregatedParams] = Field(
        default=None,
        description=("Parameters for disaggregated serving"),
    )
    conversation_params: Optional[ConversationParams] = Field(
        default=None,
        description=("Parameters for multi-turn conversation routing"),
    )
    # The context worker's tokenized prompt, so the generation worker does not
    # render it again; the _b64 form is a base64 int32 buffer.
    prompt_token_ids: Optional[List[int]] = None
    prompt_token_ids_b64: Optional[str] = None

    # doc: end-responses-extra-params
    _resolved_thinking: Optional[bool] = PrivateAttr(default=None)

    @field_validator("prompt_token_ids_b64")
    @classmethod
    def _check_prompt_token_ids_b64(cls, value: Optional[str]) -> Optional[str]:
        # Decoded during routing and preprocessing, after validation; a bad
        # value must be a 400 here rather than an internal error there.
        if not value:
            return value
        try:
            raw = base64.b64decode(value, validate=True)
        except ValueError as error:
            raise ValueError(
                "prompt_token_ids_b64 is not valid base64") from error
        if len(raw) % 4:
            raise ValueError(
                "prompt_token_ids_b64 is not a buffer of int32 token ids")
        return value

    def relayed_prompt_token_ids(self) -> Optional[List[int]]:
        """The prompt the orchestrator relayed from the context worker, if any.

        Only a generation-only handoff carries one. On any other request the
        fields are ignored, so the prompt is rendered from the request and the
        response echoes what was actually prefilled.
        """
        params = self.disaggregated_params
        if params is None or params.request_type != "generation_only":
            return None
        if self.prompt_token_ids is not None:
            return self.prompt_token_ids
        if not self.prompt_token_ids_b64:
            return None
        import numpy as np
        return np.frombuffer(base64.b64decode(self.prompt_token_ids_b64),
                             dtype=np.int32).tolist()

    _DEFAULT_SAMPLING_PARAMS = {
        "temperature": 1.0,
        "top_p": 1.0,
    }

    def to_sampling_params(
        self,
        default_sampling_params: Optional[dict] = None,
        reasoning_parser: Optional[str] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> SamplingParams:
        validate_tools_for(reasoning_parser, self.tools)
        max_tokens = None
        if self.max_output_tokens is not None:
            max_tokens = self.max_output_tokens

        default_sampling_params = default_sampling_params or {}
        if (temperature := self.temperature) is None:
            temperature = default_sampling_params.get(
                "temperature", self._DEFAULT_SAMPLING_PARAMS["temperature"])
        if (top_p := self.top_p) is None:
            top_p = default_sampling_params.get(
                "top_p", self._DEFAULT_SAMPLING_PARAMS["top_p"])
        stop_token_ids = default_sampling_params.get("stop_token_ids", None)

        # Structured output
        guided_decoding = None
        if self.text is not None and self.text.format is not None:
            guided_decoding = _response_format_text_config_to_guided_decoding_params(
                self.text.format,
                reasoning_parser=reasoning_parser,
                chat_template_kwargs=chat_template_kwargs)

        # Responses output carries no logprobs: leave them unset unless the
        # request asks for them with a positive top_logprobs.
        logprobs = (self.top_logprobs if "top_logprobs" in self.model_fields_set
                    and self.top_logprobs else None)
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            logprobs=logprobs,
            stop_token_ids=stop_token_ids,
            guided_decoding=guided_decoding,
            thinking_token_budget=self.thinking_token_budget,
        )
        _record_sampling_params_request_fields(self, sampling_params)
        return sampling_params

    @model_validator(mode="before")
    @classmethod
    def _refuse_prompt_embeds(cls, data: Any) -> Any:
        """Refuse ``prompt_embeds``, which the unknown-field allowance would drop."""
        if isinstance(data, dict) and "prompt_embeds" in data:
            raise ValueError("/v1/responses does not accept prompt_embeds; "
                             "send them to /v1/completions.")
        return data

    @model_validator(mode="before")
    @classmethod
    def _null_top_level_fields_mean_unset(cls, data):
        """Drop explicitly-null top-level fields so they take their defaults.

        Shallow on purpose: ``input`` items are scrubbed recursively by their
        own validator, and the remaining structured fields are Optional
        throughout. A null required field (``model``, ``input``) still
        reports as missing.
        """
        if not isinstance(data, dict):
            return data
        return {k: v for k, v in data.items() if v is not None}

    @model_validator(mode="before")
    @classmethod
    def hoist_additional_tools(cls, data: Any) -> Any:
        """Move the tools of an ``additional_tools`` input item into ``tools``.

        Codex declares its tools that way; hoisted here, they are validated as
        tools and resolve when the reply's calls are parsed. Malformed shapes
        are left in place for validation to reject.
        """
        if not isinstance(data, dict):
            return data
        items = data.get("input")
        tools = data.get("tools")
        if not isinstance(items, list) or not isinstance(
                tools, (list, type(None))):
            return data
        hoisted = []
        kept = []
        for item in items:
            if (isinstance(item, dict)
                    and item.get("type") == "additional_tools"
                    and isinstance(item.get("tools"), list)):
                hoisted.extend(item["tools"])
            else:
                kept.append(item)
        if not hoisted:
            return data
        data = dict(data)
        data["input"] = kept
        data["tools"] = list(data.get("tools") or []) + hoisted
        return data

    @model_validator(mode="before")
    @classmethod
    def validate_background(cls, data):
        if not data.get("background"):
            return data
        if not data.get("store", True):
            raise ValueError("background can only be used when `store` is true")
        return data

    @model_validator(mode="before")
    @classmethod
    def validate_prompt(cls, data):
        if data.get("prompt") is not None:
            raise ValueError("prompt template is not supported")
        return data

    @field_validator("thinking_token_budget", mode="before")
    @classmethod
    def check_thinking_token_budget(cls, value):
        return validate_thinking_token_budget(value)


class InputTokensDetails(OpenAIBaseModel):
    cached_tokens: int
    # Required by the openai SDK models that re-validate this payload when it
    # is embedded in a streaming event. Omitting it fails validation while the
    # response is being streamed, which truncates the stream with no
    # terminating event and leaves the client waiting forever. Prompt cache
    # writes are not tracked separately, so this is reported as zero.
    cache_write_tokens: int = 0


class OutputTokensDetails(OpenAIBaseModel):
    reasoning_tokens: int


class ResponseUsage(OpenAIBaseModel):
    input_tokens: int
    input_tokens_details: InputTokensDetails
    output_tokens: int
    output_tokens_details: OutputTokensDetails
    total_tokens: int


StreamingResponsesResponse: TypeAlias = Union[
    ResponseCreatedEvent,
    ResponseInProgressEvent,
    ResponseCompletedEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseReasoningTextDeltaEvent,
    ResponseReasoningTextDoneEvent,
    ResponseCodeInterpreterCallInProgressEvent,
    ResponseCodeInterpreterCallCodeDeltaEvent,
    ResponseWebSearchCallInProgressEvent,
    ResponseWebSearchCallSearchingEvent,
    ResponseWebSearchCallCompletedEvent,
    ResponseCodeInterpreterCallCodeDoneEvent,
    ResponseCodeInterpreterCallInterpretingEvent,
    ResponseCodeInterpreterCallCompletedEvent,
]

_RESPONSES_HANDOFF_FIELDS = (
    "disaggregated_params",
    "prompt_token_ids",
    "prompt_token_ids_b64",
    "finish_reason",
)


class ResponsesResponse(OpenAIBaseModel):
    id: str = Field(default_factory=lambda: f"resp_{str(uuid.uuid4().hex)}")
    created_at: int = Field(default_factory=lambda: int(time.time()))
    # error: Optional[ResponseError] = None
    incomplete_details: Optional[IncompleteDetails] = None
    instructions: Optional[str] = None
    metadata: Optional[Metadata] = None
    model: str
    object: Literal["response"] = "response"
    output: list[ResponseOutputItem]
    parallel_tool_calls: bool
    temperature: float
    tool_choice: ToolChoice
    tools: list[Tool]
    top_p: float
    background: bool
    max_output_tokens: Optional[int] = None
    max_tool_calls: Optional[int] = None
    previous_response_id: Optional[str] = None
    prompt: Optional[ResponsePrompt] = None
    reasoning: Optional[Reasoning] = None
    service_tier: Literal["auto", "default", "flex", "scale", "priority"]
    status: ResponseStatus
    text: Optional[ResponseTextConfig] = None
    top_logprobs: int
    truncation: Literal["auto", "disabled"]
    usage: Optional[ResponseUsage] = None
    user: Optional[str] = None

    # TensorRT-LLM extensions, set only on a context-only response: the
    # disaggregated handoff, and the engine's raw finish reason, which tells the
    # orchestrator whether a generation phase is pending ("length" and
    # "not_finished" both map to status "incomplete").
    disaggregated_params: Optional[DisaggregatedParams] = Field(default=None)
    prompt_token_ids: Optional[List[int]] = None
    prompt_token_ids_b64: Optional[str] = None
    finish_reason: Optional[str] = None

    @model_serializer(mode="wrap")
    def _omit_absent_handoff(self, handler: Any) -> Any:
        # The handoff fields are unset on every response a client sees, so they
        # are left out rather than serialized as null in each body and event.
        data = handler(self)
        if isinstance(data, dict):
            for key in _RESPONSES_HANDOFF_FIELDS:
                if data.get(key, ...) is None:
                    data.pop(key)
        return data

    @classmethod
    def from_request(
        cls,
        request: ResponsesRequest,
        sampling_params: SamplingParams,
        model_name: str,
        created_time: int,
        output: list[ResponseOutputItem],
        status: ResponseStatus,
        usage: Optional[ResponseUsage] = None,
    ) -> "ResponsesResponse":
        return cls(
            id=request.request_id,
            created_at=created_time,
            instructions=request.instructions,
            metadata=request.metadata,
            model=model_name,
            output=output,
            parallel_tool_calls=request.parallel_tool_calls,
            temperature=sampling_params.temperature,
            tool_choice=request.tool_choice,
            tools=request.tools,
            top_p=sampling_params.top_p,
            background=request.background,
            max_output_tokens=sampling_params.max_tokens,
            max_tool_calls=request.max_tool_calls,
            previous_response_id=request.previous_response_id,
            prompt=request.prompt,
            reasoning=request.reasoning,
            service_tier=request.service_tier,
            status=status,
            text=request.text,
            top_logprobs=sampling_params.logprobs or 0,
            truncation=request.truncation,
            user=request.user,
            usage=usage,
        )


class ResponsesStreamResponse(OpenAIBaseModel):
    response: ResponsesResponse
    sequence_number: int
    type: Literal["response.created", "response.in_progress",
                  "response.completed", "response.failed",
                  "response.incomplete"]


class MemoryUpdateRequest(OpenAIBaseModel):
    tags: list[str] = Field(
        min_length=1,
        description="Memory tags to release/resume, e.g. ['model', 'kv_cache']")


class RuntimeMemoryUpdateRequest(OpenAIBaseModel):
    tags: Optional[List[str]] = Field(
        default=None,
        description="Memory tags to release/resume; omit to select defaults")


class UpdateWeightsRequest(OpenAIBaseModel):
    weights: Optional[Dict[str, str]] = Field(
        default=None,
        description="Weight handles dict, or None to finalize update")


def encode_opaque_state(opaque_state: Optional[bytes]) -> Optional[str]:
    if opaque_state is None:
        return None
    return base64.b64encode(opaque_state).decode("utf-8")


def decode_opaque_state(encoded_opaque_state: Optional[str]) -> Optional[bytes]:
    if encoded_opaque_state is None:
        return None
    return base64.b64decode(encoded_opaque_state)


def _serialize_first_gen_log_probs(
        first_gen_log_probs: Optional[list]) -> Optional[List]:
    """Serialize ``list[dict[int, Logprob]] | list[float]`` to a JSON-safe form.

    - Default (verbose) format: each position is a ``dict[int, Logprob]`` and is
      serialized as a list of ``{token_id, logprob, rank}`` dicts.
    - Simple format: each position is a ``float``; passed through verbatim.
    """
    if first_gen_log_probs is None:
        return None
    if not isinstance(first_gen_log_probs, list):
        raise ValueError("first_gen_log_probs must be a list")
    result = []
    for i, pos in enumerate(first_gen_log_probs):
        if isinstance(pos, dict):
            result.append([{
                "token_id": tid,
                "logprob": lp.logprob,
                "rank": lp.rank
            } for tid, lp in pos.items()])
        elif isinstance(pos, (float, int)):
            # Simple format: per-token sampled logprob.
            result.append(float(pos))
        else:
            raise ValueError(
                f"first_gen_log_probs[{i}] must be a dict or float, got {type(pos)}"
            )
    return result


def _deserialize_first_gen_log_probs(
    serialized: Optional[List], ) -> Optional[list]:
    """Inverse of :func:`_serialize_first_gen_log_probs`.

    Returns either ``list[dict[int, Logprob]]`` (default format) or
    ``list[float]`` (simple format) depending on the serialized payload.
    """
    if serialized is None:
        return None
    from tensorrt_llm.llmapi.engine_client.result import Logprob
    result = []
    for i, pos in enumerate(serialized):
        if isinstance(pos, (float, int)):
            result.append(float(pos))
            continue
        if not isinstance(pos, list):
            raise ValueError(
                f"first_gen_log_probs[{i}] must be a list or float, got {type(pos)}"
            )
        token_map = {}
        for j, item in enumerate(pos):
            if not isinstance(item, dict):
                raise ValueError(
                    f"first_gen_log_probs[{i}][{j}] must be a dict")
            if "token_id" not in item or "logprob" not in item:
                raise ValueError(
                    f"first_gen_log_probs[{i}][{j}] missing required keys "
                    "'token_id' and/or 'logprob'")
            token_map[item["token_id"]] = Logprob(logprob=item["logprob"],
                                                  rank=item.get("rank"))
        result.append(token_map)
    return result


def _serialize_first_gen_logits(
    first_gen_logits: Optional[list], ) -> Optional[List]:
    """Serialize list[torch.Tensor] to JSON-safe list[dict] with base64 data."""
    if first_gen_logits is None:
        return None
    result = []
    for i, tensor in enumerate(first_gen_logits):
        t = tensor.contiguous().cpu()
        if t.dtype == torch.bfloat16:
            t = t.to(torch.float16)
        np_array = t.numpy()
        result.append({
            "data": base64.b64encode(np_array.tobytes()).decode(),
            "shape": list(np_array.shape),
            "dtype": str(np_array.dtype),
        })
    return result


def _deserialize_first_gen_logits(
    serialized: Optional[List], ) -> Optional[list]:
    """Deserialize JSON list[dict] back to list[torch.Tensor]."""
    if serialized is None:
        return None
    import numpy as np
    result = []
    for i, item in enumerate(serialized):
        if not isinstance(item, dict):
            raise ValueError(
                f"first_gen_logits[{i}] must be a dict, got {type(item)}")
        for key in ("data", "shape", "dtype"):
            if key not in item:
                raise ValueError(
                    f"first_gen_logits[{i}] missing required key '{key}'")
        np_array = np.frombuffer(
            base64.b64decode(item["data"]),
            dtype=np.dtype(item["dtype"]),
        ).reshape(item["shape"])
        result.append(torch.from_numpy(np_array.copy()))
    return result


def to_disaggregated_params(
        tllm_disagg_params: LlmDisaggregatedParams) -> DisaggregatedParams:
    if tllm_disagg_params is None:
        return None
    ctx_usage = tllm_disagg_params.ctx_usage
    if ctx_usage is not None and not isinstance(ctx_usage, UsageInfo):
        ctx_usage = UsageInfo.model_validate(ctx_usage)
    return DisaggregatedParams(
        request_type=tllm_disagg_params.request_type,
        first_gen_tokens=tllm_disagg_params.first_gen_tokens,
        first_gen_log_probs=_serialize_first_gen_log_probs(
            tllm_disagg_params.first_gen_log_probs),
        first_gen_logits=_serialize_first_gen_logits(
            tllm_disagg_params.first_gen_logits),
        ctx_request_id=tllm_disagg_params.ctx_request_id,
        encoded_opaque_state=encode_opaque_state(
            tllm_disagg_params.opaque_state),
        draft_tokens=tllm_disagg_params.draft_tokens,
        disagg_request_id=tllm_disagg_params.disagg_request_id,
        ctx_dp_rank=tllm_disagg_params.ctx_dp_rank,
        ctx_info_endpoint=tllm_disagg_params.ctx_info_endpoint,
        schedule_style=tllm_disagg_params.schedule_style,
        ctx_usage=ctx_usage,
        remote_tail_start=tllm_disagg_params.remote_tail_start,
        multimodal_positions=tllm_disagg_params.multimodal_positions,
        multimodal_lengths=tllm_disagg_params.multimodal_lengths,
    )


def to_llm_disaggregated_params(
        disaggregated_params: DisaggregatedParams) -> LlmDisaggregatedParams:
    if disaggregated_params is None:
        return None
    ctx_usage = disaggregated_params.ctx_usage
    return LlmDisaggregatedParams(
        request_type=disaggregated_params.request_type,
        first_gen_tokens=disaggregated_params.first_gen_tokens,
        first_gen_log_probs=_deserialize_first_gen_log_probs(
            disaggregated_params.first_gen_log_probs),
        first_gen_logits=_deserialize_first_gen_logits(
            disaggregated_params.first_gen_logits),
        ctx_request_id=disaggregated_params.ctx_request_id,
        opaque_state=decode_opaque_state(
            disaggregated_params.encoded_opaque_state),
        draft_tokens=disaggregated_params.draft_tokens,
        disagg_request_id=disaggregated_params.disagg_request_id,
        ctx_dp_rank=disaggregated_params.ctx_dp_rank,
        ctx_info_endpoint=disaggregated_params.ctx_info_endpoint,
        schedule_style=disaggregated_params.schedule_style,
        ctx_usage=None if ctx_usage is None else ctx_usage.model_dump(),
        remote_tail_start=disaggregated_params.remote_tail_start,
        multimodal_positions=disaggregated_params.multimodal_positions,
        multimodal_lengths=disaggregated_params.multimodal_lengths,
        orig_elapsed_s=disaggregated_params.orig_elapsed_s,
    )


def to_llm_conversation_params(
    conversation_params: Optional[ConversationParams]
) -> Optional[LlmConversationParams]:
    if conversation_params is None:
        return None
    return LlmConversationParams(
        conversation_id=conversation_params.conversation_id)


# ============================================================================
# Diffusion API Protocol Classes
# ============================================================================


class ImageGenerationRequest(OpenAIBaseModel):
    """OpenAI-compatible image generation request.

    Universal per-request fields map 1:1 to :class:`VisualGenParams`.
    Model-specific knobs (``stg_scale``, ``guidance_rescale``, …)
    travel through ``extra_params``; the executor validates each
    key against the loaded pipeline's
    ``extra_param_specs``. Unknown top-level fields are rejected
    with HTTP 422 via the inherited ``extra="forbid"`` policy.
    """

    # Prompt + transport (OpenAI-standard, always honored)
    prompt: str
    response_format: Literal["url", "b64_json", "path"] = "url"
    format: Literal["png", "webp", "jpeg", "safetensors", "pt"] = Field(
        default="png",
        description=(
            "Generation content encoding format. Image encoders write "
            "``png``/``webp``/``jpeg``; tensor encoders write "
            "``safetensors``/``pt`` for programmatic post-processing."),
    )
    seed: Optional[int] = Field(default=None,
                                ge=0,
                                description="Random seed for reproducibility.")

    # Resolution. ``size`` is OpenAI-shaped; ``width`` + ``height`` are an
    # equivalent structured alternative. Exactly one of width/height is
    # rejected by the paired validator below. Numeric fields use
    # ``gt=0`` as a safety net so zero / negative inputs are rejected
    # with HTTP 422 before reaching the pipeline.
    size: Optional[str] = Field(default=None, pattern=r"^(\d+x\d+|auto)$")
    width: Optional[int] = Field(default=None, gt=0)
    height: Optional[int] = Field(default=None, gt=0)

    # TRT-LLM-supported per-request params (1:1 with VisualGenParams fields)
    num_inference_steps: Optional[int] = Field(default=None, gt=0)
    guidance_scale: Optional[float] = Field(default=None, gt=0)
    max_sequence_length: Optional[int] = Field(default=None, gt=0)
    negative_prompt: Optional[str] = None
    n: Optional[int] = Field(
        default=None,
        gt=0,
        le=10,
        description=("Number of images to generate. Capped at 10 to match the "
                     "OpenAI images API and to bound GPU memory / disk usage."),
    )

    # Model-specific overflow
    extra_params: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Model-specific parameters forwarded to the underlying pipeline. "
            "See per-model docs for accepted keys."),
    )

    # Accepted-but-ignored OpenAI-shaped fields. The conversion no-ops; the
    # server logs WARNING when a client sets ``quality`` or ``style``, and
    # WARNING-on-mismatch for ``model``. Kept in the schema so OpenAI-SDK
    # clients don't trip ``extra="forbid"``.
    model: Optional[str] = None
    quality: Optional[Literal["standard", "hd"]] = None
    style: Optional[Literal["vivid", "natural"]] = None
    user: Optional[str] = None

    @model_validator(mode="after")
    def _check_paired_dimensions(self):
        """Reject sending exactly one of ``width`` / ``height``.

        Either both are sent (structured resolution wins over ``size``)
        or neither is sent (``size`` or pipeline default applies).
        """
        if (self.width is None) != (self.height is None):
            raise ValueError(
                "width and height must be sent together; got width="
                f"{self.width!r}, height={self.height!r}")
        return self


class ImageEditRequest(OpenAIBaseModel):
    """OpenAI-compatible image editing request.

    The server accepts the OpenAI multipart shape and a JSON/base64
    shape for tests and non-SDK clients. Model-specific knobs travel
    through ``extra_params`` and are validated by the loaded visual
    generation pipeline.
    """

    prompt: str
    image: Union[str, UploadFile, List[Union[str, UploadFile]]] = Field(
        description="Input image or images to edit.")
    mask: Optional[Union[str, UploadFile]] = Field(
        default=None,
        description=
        "Optional edit mask. Currently accepted for compatibility but unsupported.",
    )
    response_format: Literal["url", "b64_json", "path"] = "url"
    output_format: Literal["png", "webp", "jpeg"] = Field(
        default="png",
        validation_alias=AliasChoices("output_format", "format"),
        description="Edited image content encoding format.",
    )
    seed: Optional[int] = Field(default=None,
                                ge=0,
                                description="Random seed for reproducibility.")

    size: Optional[str] = Field(default=None, pattern=r"^(\d+x\d+|auto)$")
    width: Optional[int] = Field(default=None, gt=0)
    height: Optional[int] = Field(default=None, gt=0)

    num_inference_steps: Optional[int] = Field(default=None, gt=0)
    guidance_scale: Optional[float] = Field(default=None, gt=0)
    max_sequence_length: Optional[int] = Field(default=None, gt=0)
    negative_prompt: Optional[str] = None
    n: Optional[int] = Field(
        default=None,
        gt=0,
        le=10,
        description=("Number of edited images to generate. Capped at 10 to "
                     "match the OpenAI images API."),
    )

    extra_params: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Model-specific parameters forwarded to the underlying pipeline. "
            "See per-model docs for accepted keys."),
    )

    model: Optional[str] = None
    quality: Optional[Literal["standard", "hd"]] = None
    user: Optional[str] = None

    @model_validator(mode="after")
    def _check_paired_dimensions(self):
        if isinstance(self.image, list) and not self.image:
            raise ValueError("image must contain at least one input image")
        if (self.width is None) != (self.height is None):
            raise ValueError(
                "width and height must be sent together; got width="
                f"{self.width!r}, height={self.height!r}")
        return self


class ImageObject(OpenAIBaseModel):
    """Generated image object in the response."""
    b64_json: Optional[str] = None
    url: Optional[str] = None
    path: Optional[str] = None
    revised_prompt: Optional[str] = None


class ImageGenerationResponse(OpenAIBaseModel):
    """Response from image generation endpoint.

    ``output_format`` reports the encoding actually applied to the
    returned bytes / files so clients can decode or label the payload
    correctly. Image encoders are ``"png"``/``"webp"``/``"jpeg"``;
    tensor formats are ``"safetensors"``/``"pt"``.
    """

    created: int = Field(default_factory=lambda: int(time.time()))
    data: List[ImageObject]
    output_format: Literal["png", "webp", "jpeg", "safetensors", "pt"] = "png"
    quality: Literal["low", "medium", "high"] = "medium"
    size: Optional[str] = None


class MediaReferenceItem(OpenAIBaseModel):
    """One media reference (image / video / audio) for conditioning (mirrors ``MediaRef``).

    ``format`` declares how to read ``content``; it is required, so no wire form
    is ever guessed. The request field it sits in (``image_reference`` /
    ``video_reference`` / ``audio_reference``) fixes the modality. ``role`` is
    required only when it is ambiguous — a model with more than one required role
    for that modality; a single role, or a single required role (e.g. i2v
    first_frame), is inferred.
    """

    content: str = Field(
        description="The reference payload, in the form declared by ``format``."
    )
    format: Literal["path", "url", "base64"] = Field(description=(
        "Wire form of ``content``: ``path`` (a server-side file under the "
        "directory named by ``TRTLLM_MEDIA_ALLOWED_INPUT_DIR``; a ``file://`` "
        "URI is also accepted; at most 200 MiB per file and 512 MiB across "
        "the ``path`` references of one request), ``url`` (``http(s)``, fetched "
        "through the SSRF-guarded loader), or ``base64`` (a ``data:`` URI is "
        "also accepted). Raw bytes reach the server as a multipart upload, "
        "which carries no ``format`` of its own. Distinct from the top-level "
        "``format``, which selects the *output* encoding."))
    role: Optional[MediaRole] = Field(
        default=None,
        description="Which conditioning slot this reference fills. Required only "
        "when the target model accepts this modality in more than one slot; omit "
        "it when the model leaves no ambiguity.",
    )


class VideoGenerationRequest(OpenAIBaseModel):
    """Video generation request (extended API).

    Universal per-request fields map 1:1 to :class:`VisualGenParams`.
    Model-specific knobs travel through ``extra_params``. Unknown
    top-level fields are rejected with HTTP 422 via the inherited
    ``extra="forbid"`` policy.
    """

    # Prompt + transport
    prompt: str
    response_format: Literal["file", "path"] = "file"
    format: Literal["mp4", "avi", "auto", "safetensors", "pt"] = Field(
        default="auto",
        description=(
            "Generation content encoding format. Video encoders write "
            "``mp4``/``avi``/``auto``; tensor encoders write "
            "``safetensors``/``pt`` and carry video, audio, and scalar "
            "metadata (frame rate, audio sample rate) in one payload."),
    )
    seed: Optional[int] = Field(default=None,
                                ge=0,
                                description="Random seed for reproducibility.")
    image_reference: Optional[Union[UploadFile, MediaReferenceItem, List[Union[
        UploadFile, MediaReferenceItem]]]] = Field(
            default=None,
            description=
            ("Image reference(s) conditioning generation (e.g. image-to-video "
             "first frame). Send a ``{content, format, role}`` object or a list "
             "of them, where ``format`` is ``path`` / ``url`` / ``base64``; or "
             "upload image files via repeated multipart fields, whose format "
             "is implied. "
             "PNG or JPEG only — HEIF/AVIF are not supported."),
        )
    video_reference: Optional[Union[UploadFile, MediaReferenceItem, List[Union[
        UploadFile, MediaReferenceItem]]]] = Field(
            default=None,
            description=
            ("Video reference(s) conditioning generation (video-to-video). Send "
             "a ``{content, format}`` object or a list of them, where ``format`` "
             "is ``path`` / ``url`` / ``base64``; or upload video files "
             "via repeated multipart fields, whose format is implied. MP4 or AVI, "
             "with H.264 the "
             "tested codec and others best-effort."),
        )
    audio_reference: Optional[Union[UploadFile, MediaReferenceItem, List[Union[
        UploadFile, MediaReferenceItem]]]] = Field(
            default=None,
            description=
            ("Audio reference(s) conditioning generation. Send a "
             "``{content, format}`` object or a list of them, where ``format`` "
             "is ``path`` / ``url`` / ``base64``; or upload audio "
             "files via repeated multipart fields, whose format is implied. "
             "Accepted only by "
             "models that declare an audio reference slot."),
        )
    input_reference: Optional[Union[str, UploadFile]] = Field(
        default=None,
        description=
        ("Deprecated. A single image or video reference, routed by content "
         "signature to image-to-video or video-to-video. A JSON request carries "
         "base64 bytes; a multipart request uploads the file. Kept for backward "
         "compatibility; prefer the typed ``image_reference`` / "
         "``video_reference`` fields, which take precedence — this field is "
         "ignored whenever a typed ``image_reference`` or ``video_reference`` "
         "is provided."),
    )

    # Resolution
    size: Optional[str] = Field(default=None, pattern=r"^(\d+x\d+|auto)$")
    width: Optional[int] = Field(default=None, gt=0)
    height: Optional[int] = Field(default=None, gt=0)

    # Frame budget. ``num_frames`` is preferred; if absent the engine
    # derives it from ``seconds * frame_rate``. ``frame_rate`` is the
    # canonical name (matches the Python field); ``fps`` is an alias for
    # OpenAI-shape clients via ``populate_by_name=True``.
    # All three constrain to strictly positive values so a zero
    # ``frame_rate`` (division-by-zero in the AVI fallback) or a
    # negative ``num_frames`` are rejected with HTTP 422 before
    # reaching the encoder.
    # Upper bounds keep request-boundary protection against requests
    # that can exhaust GPU memory or pin the server on unbounded work.
    # The numbers are generous (a minute of video at 120 fps) so common
    # workloads pass; clients that need larger budgets can lift the cap
    # at deployment time.
    num_frames: Optional[int] = Field(default=None, gt=0, le=7200)
    seconds: Optional[float] = Field(default=None, gt=0, le=60.0)
    frame_rate: Optional[float] = Field(default=None,
                                        alias="fps",
                                        gt=0,
                                        le=120.0)

    # TRT-LLM-supported per-request params (1:1 with VisualGenParams)
    num_inference_steps: Optional[int] = Field(default=None, gt=0)
    guidance_scale: Optional[float] = Field(default=None, gt=0)
    max_sequence_length: Optional[int] = Field(default=None, gt=0)
    negative_prompt: Optional[str] = None

    # Model-specific overflow
    extra_params: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Model-specific parameters forwarded to the underlying pipeline. "
            "See per-model docs for accepted keys."),
    )

    # Accepted-but-ignored OpenAI-shaped field
    model: Optional[str] = None

    @model_validator(mode="after")
    def _check_paired_dimensions(self):
        """Reject sending exactly one of ``width`` / ``height``."""
        if (self.width is None) != (self.height is None):
            raise ValueError(
                "width and height must be sent together; got width="
                f"{self.width!r}, height={self.height!r}")
        return self

    @field_validator("response_format", mode="before")
    @classmethod
    def _reject_removed_response_format(cls, value):
        """Give migrating callers an actionable error for removed values.

        ``url``/``b64_json`` were valid before the transport rewrite; run
        before the ``Literal`` check so the error names the replacement
        instead of the generic "Input should be 'file' or 'path'".
        """
        removed = {
            "url":
            ("'url' was removed for video; use 'file' (raw bytes -- the "
             "old 'url' behavior, renamed) or 'path' (server-side path)."),
            "b64_json": ("'b64_json' was removed for video; use 'file' (raw "
                         "bytes) or 'path' (server-side path)."),
        }
        if isinstance(value, str) and value in removed:
            raise ValueError(removed[value])
        return value


class VideoJob(OpenAIBaseModel):
    """Metadata for an asynchronous video generation job.

    Follows the OpenAI Videos API specification:
    https://platform.openai.com/docs/api-reference/videos
    """
    completed_at: Optional[int] = Field(
        default=None, description="Unix timestamp of completion")
    created_at: int = Field(description="Unix timestamp of creation")
    error: Optional[str] = Field(default=None,
                                 description="Error message if failed")
    expires_at: Optional[int] = Field(
        default=None, description="Unix timestamp of expiration")
    id: str = Field(description="Unique identifier for the video")
    model: str = Field(description="The model used for generation")
    object: str = Field(default="video", description="Object type")
    progress: Optional[int] = Field(
        default=None,
        description="Progress of the video generation job (0-100)")
    prompt: str = Field(description="The prompt used to generate the video")
    status: Literal["queued", "generating", "postprocessing", "completed",
                    "failed"] = Field(description=(
                        "Current status of the video generation job. "
                        "``generating`` (model inference) becomes "
                        "``postprocessing`` (encode and/or write the output "
                        "file) when inference finishes, then ``completed`` "
                        "once downloadable via ``/content``."))

    # Video properties
    duration: Optional[float] = Field(default=None,
                                      description="Video duration in seconds")
    fps: Optional[float] = Field(
        default=None,
        description=(
            "Frames per second. Float to preserve cinematic rates such "
            "as 23.976 / 29.97 that some encoders / pipelines use."),
    )
    size: Optional[str] = Field(default=None,
                                description="Video dimensions in 'WxH' format")
    # exclude=True: internal file-location for /content resolution + delete;
    # never on the wire (the path payload is the hand-built {id, output_path}
    # envelope in /content), so status/list model_dump() stays status-only.
    output_path: Optional[str] = Field(
        default=None,
        exclude=True,
        description="Server-side saved path (internal; excluded from the wire)."
    )
    output_paths: Optional[List[str]] = Field(
        default=None,
        exclude=True,
        description=
        "Server-side paths for n>1 (internal; excluded from the wire).")
    # exclude=True internal timings, never on the wire (status/list
    # model_dump() stays status-only). ``request_started`` carries the
    # steady-clock ``server_arrival_time``; the background task computes
    # ``total`` from it and stores the header timings
    # (``generation``/``denoise``/``total``) in ``timing_metrics`` so
    # ``/content`` emits the same Server-Timing header as the sync route.
    request_started: Optional[float] = Field(default=None, exclude=True)
    timing_metrics: Optional[Dict[str, float]] = Field(default=None,
                                                       exclude=True)
    response_format: Optional[Literal["file", "path"]] = Field(
        default=None,
        description=(
            "Transport the client requested. ``GET /v1/videos/{id}/content`` "
            "honors this: ``path`` returns the server-side output path(s) in a "
            "JSON envelope; ``file`` (or unset) returns the file as a "
            "``FileResponse`` download."),
    )


class VideoJobList(OpenAIBaseModel):
    """Response from listing video jobs endpoint."""
    data: List[VideoJob] = Field(description="List of video jobs")
    object: str = Field(default="list", description="Object type")


UCompletionRequest = Union[CompletionRequest, ChatCompletionRequest]
UCompletionResponse = Union[CompletionResponse, ChatCompletionResponse]

ProfileActivity = Literal["CPU", "GPU", "CUDA_PROFILER"]


class StartProfileRequest(OpenAIBaseModel):
    """Request body for the POST /start_profile endpoint."""
    output_dir: Optional[str] = Field(
        default=None,
        description="Directory where chrome traces are written. Defaults "
        "to the TLLM_TORCH_PROFILER_DIR environment variable, "
        "then a temporary directory.")
    num_steps: Optional[PositiveInt] = Field(
        default=None,
        description="Number of iterations to profile. Must be >= 1 if "
        "provided; if omitted, profiling runs until /stop_profile is "
        "called. ``num_steps == 0`` is rejected because the profile "
        "window would never close — the stop iteration would equal the "
        "start iteration, profile_step() would discard the stop marker "
        "as stale, and the window would run forever.")
    start_step: NonNegativeInt = Field(
        default=0,
        description="Skip this many iterations before profiling begins. "
        "Must be >= 0.")
    activities: List[ProfileActivity] = Field(
        default_factory=lambda: ["CPU", "GPU"],
        description="Which activities to trace. Supported values: "
        "'CPU', 'GPU', 'CUDA_PROFILER'. Unknown values are rejected at "
        "schema validation time.")
