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

from collections.abc import Mapping
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import xgrammar
from pydantic import (BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt,
                      PrivateAttr, field_validator, model_serializer,
                      model_validator)
from typing_extensions import TypeAlias

from tensorrt_llm.kv_hints import KvHintsEnvelope
from tensorrt_llm.kv_hints.protocol import admit_kv_hints
from tensorrt_llm.llmapi import DisaggScheduleStyle

# Beam-search stopping mode as exposed over HTTP, mirroring the HuggingFace
# Transformers interface. The engine encodes it as an integer, but that encoding
# is an implementation detail and is kept out of the public schema.
EarlyStopping: TypeAlias = Union[bool, Literal["never"]]


def ensure_request_chat_template_allowed(request: Any,
                                         allow_request_chat_template: bool):
    """Enforce permission for request-level template selection.

    Args:
        request: Request with optional ``chat_template`` and
            ``chat_template_kwargs`` attributes. Direct values and mapping entries
            named ``chat_template`` require permission unless they are ``None``.
            Non-mapping kwargs are ignored.
        allow_request_chat_template: Whether request-level templates are permitted.

    Raises:
        ValueError: The request supplies a template without permission.
    """
    chat_template_kwargs = getattr(request, "chat_template_kwargs", None)
    if (not allow_request_chat_template
            and (getattr(request, "chat_template", None) is not None or
                 (isinstance(chat_template_kwargs, Mapping)
                  and chat_template_kwargs.get("chat_template") is not None))):
        raise ValueError(
            "chat_template cannot be supplied per request unless request-level "
            "chat templates are enabled at server startup.")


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
    encoded_opaque_state: Optional[str] = Field(default=None, repr=False)
    draft_tokens: Optional[List[int]] = None
    disagg_request_id: Optional[int] = None
    context_cancellation_token: Optional[str] = Field(
        default=None,
        repr=False,
        min_length=1,
        max_length=512,
        description="Authenticated, single-use context cancellation reservation."
    )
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

    @field_validator("request_type")
    @classmethod
    def _lower_request_type(cls, value: str) -> str:
        # The engine reads request_type in any letter case. Lower-cased once
        # here, where a request is parsed, it reads the same in every route,
        # router and check, which compare it to lower-case names.
        return value.lower()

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
