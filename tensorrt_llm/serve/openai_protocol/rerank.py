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

import uuid
from typing import Literal

from pydantic import Field, NonNegativeInt, PositiveInt, field_validator

from tensorrt_llm.serve.openai_protocol.common import OpenAIBaseModel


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

    @field_validator("max_tokens_per_doc",
                     mode="before",
                     json_schema_input_type=PositiveInt | None)
    @classmethod
    def default_null_max_tokens_per_doc(cls, value):
        # Cohere reads an explicit null as unset. LangChain's CohereRerank
        # always sends it.
        if value is None:
            return cls.model_fields["max_tokens_per_doc"].default
        return value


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
