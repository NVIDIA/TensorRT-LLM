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
"""Shared CPU-only BaseLLM stubs for request-admission unit tests."""

from collections.abc import Callable, Mapping

from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.llmapi.engine_client.result import GenerationResult
from tensorrt_llm.llmapi.llm import BaseLLM
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.scheduling_params import SchedulingParams

InputProcessorFn = Callable[[object, SamplingParams], tuple[list[int], Mapping[str, object] | None]]


class RecordingExecutor:
    """In-memory executor stub recording submitted requests without running a model."""

    def __init__(self) -> None:
        self.submitted_sampling_params: list[SamplingParams] = []
        self.scheduling_params: list[SchedulingParams | None] = []
        self.submitted_multimodal_params: list[MultimodalParams | None] = []

    def is_shutdown(self) -> bool:
        return False

    def shutdown(self) -> None:
        pass

    def generate_async(
        self,
        prompt_token_ids: list[int],
        *,
        sampling_params: SamplingParams,
        streaming: bool = False,
        multimodal_params: MultimodalParams | None = None,
        scheduling_params: SchedulingParams | None = None,
        **_kwargs: object,
    ) -> GenerationResult:
        self.submitted_sampling_params.append(sampling_params)
        self.scheduling_params.append(scheduling_params)
        self.submitted_multimodal_params.append(multimodal_params)
        req = GenerationRequest(prompt_token_ids, sampling_params, streaming=streaming)
        req.set_id(len(self.submitted_sampling_params))
        result = GenerationResult(req)
        result._done = True
        return result


class RecordingInputProcessor:
    """Input processor stub that records prompts passed to preprocessing."""

    multimodal_hashing_supported = False

    def __init__(self) -> None:
        self.calls: list[object] = []

    def __call__(self, inputs: object, sampling_params: SamplingParams) -> tuple[list[int], None]:
        del sampling_params
        self.calls.append(inputs)
        return [1, 2, 3], None


class ExecutorStubLLM(BaseLLM):
    """Real BaseLLM initialized via BaseLLM.__init__, stubbing only model/executor build."""

    def __init__(
        self,
        *,
        guided_decoding_backend: str | None = None,
        tokenizer: object = None,
        input_processor: InputProcessorFn | None = None,
    ) -> None:
        self._stub_executor = RecordingExecutor()
        self._stub_tokenizer = tokenizer
        self._stub_input_processor = input_processor
        super().__init__(
            model="dummy",
            backend="pytorch",
            skip_tokenizer_init=True,
            guided_decoding_backend=guided_decoding_backend,
        )

    def _build_model(self) -> None:
        self._tokenizer = self._stub_tokenizer
        if self._stub_input_processor is not None:
            self.input_processor = self._stub_input_processor
        else:
            self.input_processor = lambda inputs, sp: (
                inputs["prompt_token_ids"]
                if isinstance(inputs, dict) and "prompt_token_ids" in inputs
                else [1, 2, 3],
                None,
            )
        self._executor = self._stub_executor
