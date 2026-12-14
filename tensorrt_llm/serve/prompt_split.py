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
"""Validate prompt splits and carry the context worker's handoff state."""

from typing import Any, Callable, Optional, Union

from tensorrt_llm.inputs.model_config import resolve_top_level_model_type
from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor
from tensorrt_llm.llmapi import DisaggregatedParams as LlmDisaggregatedParams
from tensorrt_llm.llmapi.llm import PreprocessedInputs
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionRequest,
    CompletionResponse,
)
from tensorrt_llm.serve.serving_extensions import get_serving_extension


def resolve_prompt_split(
    request: Union[ChatCompletionRequest, CompletionRequest],
    model_config: Any,
    generator: Any,
) -> tuple[Optional[int], Optional[bool]]:
    """Return the suffix length and, only on the source, the MTP flag to relay."""
    wire = request.disaggregated_params
    if request.context_token_count is not None:
        raise ValueError("context_token_count requires the disaggregated serving proxy")
    if request.prefill_backoff is None and (wire is None or wire.remote_tail_start is None):
        return None, None
    spec = getattr(generator.args, "speculative_config", None)
    if (
        wire is not None
        and (wire.request_type == "context_only" or wire.split_mtp_enabled is not None)
        and spec is not None
        and not spec.spec_dec_mode.is_mtp_eagle_one_model()
    ):
        raise ValueError("Prompt split supports only one-model MTP")
    mtp_enabled = spec is not None
    backoff = prepare_prompt_split(request, model_config, mtp_enabled=mtp_enabled)
    if wire is not None and wire.request_type == "context_only":
        return backoff, mtp_enabled
    return None, None


def prepare_prompt_split(
    request: Union[ChatCompletionRequest, CompletionRequest],
    model_config: Any,
    *,
    mtp_enabled: bool,
) -> Optional[int]:
    """Validate the handoff and resolve the requested suffix length before prefill."""
    wire = request.disaggregated_params
    backoff = request.prefill_backoff
    if wire is None or (backoff is not None and wire.request_type != "context_only"):
        raise ValueError("prefill_backoff requires a context-only request")
    extension = get_serving_extension(resolve_top_level_model_type(model_config))
    minimum = extension.prefill_backoff(model_config, mtp_enabled=mtp_enabled)
    if wire.request_type == "generation_only":
        # CSA2 replay has its own handoff contract and carries no split metadata.
        if not extension.supports_prompt_split and wire.split_mtp_enabled is None:
            return None
        if not extension.supports_prompt_split or wire.split_mtp_enabled != mtp_enabled:
            raise ValueError("Prompt split requires matching MTP settings on both workers")
        return None
    if not extension.supports_prompt_split:
        raise ValueError("Prompt split is not supported by this model")
    if backoff == "auto" and minimum is None:
        raise ValueError("Automatic prefill backoff is not supported by this model")
    if request.stream:
        raise ValueError("Split context-only requests require stream=False")
    if backoff is None:
        return None
    if wire.remote_tail_start is not None:
        raise ValueError("prefill_backoff cannot be combined with remote_tail_start")
    return minimum if backoff == "auto" else backoff


def apply_prefill_backoff(
    params: Optional[LlmDisaggregatedParams], prompt_length: int, backoff: int
) -> None:
    """Resolve the boundary after template and media expansion."""
    if (
        params is None
        or params.request_type != "context_only"
        or params.remote_tail_start is not None
    ):
        raise ValueError(
            "prefill_backoff requires a context-only request without remote_tail_start"
        )
    if not 0 < backoff < prompt_length:
        raise ValueError("prefill_backoff must leave a nonempty prompt prefix and suffix")
    params.remote_tail_start = prompt_length - backoff


def attach_split_state(
    response: Union[ChatCompletionResponse, CompletionResponse],
    *,
    mtp_enabled: bool,
    decode_state: Optional[dict] = None,
) -> None:
    """Return the context worker's cache contract with the resolved boundary."""
    if (
        not isinstance(response, (ChatCompletionResponse, CompletionResponse))
        or not response.choices
        or response.choices[0].disaggregated_params is None
    ):
        raise ValueError("Missing disaggregated_params for split context response")
    handoff = response.choices[0].disaggregated_params
    if handoff.remote_tail_start is None:
        raise ValueError("Missing remote_tail_start for split context response")
    handoff.split_mtp_enabled = mtp_enabled
    if decode_state is not None:
        handoff.multimodal_decode_state = decode_state


def validate_split_media(
    request: ChatCompletionRequest,
    model_config: Any,
    *,
    can_preprocess: bool,
    has_media: bool,
) -> None:
    """Require portable positions before running either half of a media prompt."""
    wire = request.disaggregated_params
    if wire is None:
        return
    if wire.request_type == "context_only":
        if has_media and not can_preprocess:
            raise ValueError("Split media requires context preprocessing")
        return
    if wire.request_type != "generation_only" or wire.split_mtp_enabled is None:
        return
    tokens = request.prompt_token_ids
    if tokens is None:
        raise ValueError("Split generation requires expanded prompt_token_ids")
    if wire.multimodal_decode_state is not None:
        if not can_preprocess:
            raise ValueError("Cannot restore multimodal_decode_state")
        return
    extension = get_serving_extension(resolve_top_level_model_type(model_config))
    if extension.requires_split_decode_state(model_config, tokens):
        raise ValueError("Missing multimodal_decode_state for split media prompt")


def preprocess_split_media(
    processor: BaseMultimodalInputProcessor,
    preprocess: Callable[[], PreprocessedInputs],
) -> tuple[PreprocessedInputs, dict]:
    """Capture portable positions in the same thread as media preprocessing."""
    with processor.capture_decode_state() as capture:
        inputs = preprocess()
    if not capture.get("state"):
        raise ValueError("Model did not provide multimodal decode state")
    return inputs, capture["state"]
