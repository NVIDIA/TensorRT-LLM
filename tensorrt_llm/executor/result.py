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
"""Compatibility shim for ``tensorrt_llm.executor.result``.

Will be removed in the future; import from ``tensorrt_llm.llmapi.engine_client.result``
(or ``tensorrt_llm.executor.logprobs`` for logprob types).

DO NOT ADD ANYTHING TO THIS FILE.
"""

import warnings

from tensorrt_llm.executor.logprobs import (
    Logprob,
    LogProbsResult,
    SimpleTokenLogprobs,
    TokenLogprobs,
    compute_prompt_logprobs,
    prompt_logprobs_from_reduced,
    reduce_prompt_logprobs,
)
from tensorrt_llm.executor.utils import EngineDeadError, ResponseWrapper, get_metrics_dict
from tensorrt_llm.llmapi.engine_client.result import (
    CompletionOutput,
    DetokenizedGenerationResultBase,
    GenerationResult,
    GenerationResultBase,
    IterationResult,
    PostprocWorker,
)

warnings.warn(
    "tensorrt_llm.executor.result has moved to "
    "tensorrt_llm.llmapi.engine_client.result and will be removed in the future.",
    FutureWarning,
    stacklevel=2,
)

__all__ = [
    "CompletionOutput",
    "GenerationResultBase",
    "DetokenizedGenerationResultBase",
    "GenerationResult",
    "IterationResult",
    "PostprocWorker",
    "Logprob",
    "LogProbsResult",
    "SimpleTokenLogprobs",
    "TokenLogprobs",
    "compute_prompt_logprobs",
    "prompt_logprobs_from_reduced",
    "reduce_prompt_logprobs",
    "get_metrics_dict",
    "EngineDeadError",
    "ResponseWrapper",
]
