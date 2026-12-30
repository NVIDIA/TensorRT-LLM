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

from typing import Dict, List, Literal, Optional

from pydantic import (ConfigDict, Field, NonNegativeInt, PositiveInt,
                      field_validator)

from tensorrt_llm.executor.request import validate_profile_prefix
from tensorrt_llm.serve.openai_protocol.common import OpenAIBaseModel


class SwitchProfile(OpenAIBaseModel):
    model_config = ConfigDict(extra="forbid",
                              strict=True,
                              str_strip_whitespace=True)

    operation_id: str = Field(min_length=1, max_length=128)
    worker_id: str = Field(min_length=1)
    target_profile: str = Field(min_length=1)
    expected_epoch: int = Field(ge=0)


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


ProfileActivity = Literal["CPU", "GPU", "CUDA", "MEM", "CUDA_PROFILER"]


class StartProfileRequest(OpenAIBaseModel):
    """Request body for the POST /start_profile endpoint."""
    output_dir: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=4096,
        description="Directory where chrome traces are written. Defaults "
        "to the TLLM_TORCH_PROFILER_DIR environment variable, "
        "then one temporary directory for all ranks. Without runtime-control "
        "request signing, an explicit path requires TLLM_TORCH_PROFILER_DIR, "
        "must be written under it or its real path, and must resolve within it. "
        "Relative paths are resolved from that directory.")
    num_steps: Optional[PositiveInt] = Field(
        default=None,
        strict=True,
        description="Number of iterations to profile. Must be >= 1 if "
        "provided; if omitted, profiling runs until /stop_profile is "
        "called. ``num_steps == 0`` is rejected because the profile "
        "window would never close — the stop iteration would equal the "
        "start iteration, profile_step() would discard the stop marker "
        "as stale, and the window would run forever.")
    start_step: NonNegativeInt = Field(
        default=0,
        strict=True,
        description="Skip this many iterations before profiling begins. "
        "Must be >= 0.")
    activities: List[ProfileActivity] = Field(
        default_factory=lambda: ["CPU", "GPU"],
        min_length=1,
        description="Activities to trace. MEM enables memory profiling and "
        "defaults to CPU and GPU when no torch activity is selected. "
        "CUDA_PROFILER by itself captures only CUDA profiler markers.")
    with_stack: bool = Field(default=False,
                             strict=True,
                             description="Record source stack traces.")
    record_shapes: bool = Field(default=True,
                                strict=True,
                                description="Record operator input shapes.")
    profile_memory: bool = Field(default=False,
                                 strict=True,
                                 description="Track tensor memory allocations.")
    profile_prefix: Optional[str] = Field(
        default=None,
        description="Prefix for each trace filename. Must be non-empty and "
        "contain no path separators, '..', or NUL bytes. The trace "
        "basename must fit within 240 UTF-8 bytes.")

    @field_validator("profile_prefix")
    @classmethod
    def _validate_profile_prefix(cls, value: str | None) -> str | None:
        return validate_profile_prefix(value)

    @field_validator("activities", mode="before")
    @classmethod
    def _normalize_profile_activities(cls, value: object) -> object:
        if not isinstance(value, (list, tuple)):
            raise ValueError("activities must be a non-empty list or tuple.")
        return [
            name.upper() if isinstance(name, str) else name for name in value
        ]


class ContextCancellationReservationRequest(OpenAIBaseModel):
    disagg_request_id: int = Field(gt=0, strict=True)
    authorization_id: str = Field(min_length=32,
                                  max_length=32,
                                  pattern=r"^[0-9a-f]{32}$")
    authorization_expires_at_ms: int = Field(ge=0, strict=True)


class ContextCancellationRequest(OpenAIBaseModel):
    token: str = Field(min_length=1, max_length=512, repr=False)
