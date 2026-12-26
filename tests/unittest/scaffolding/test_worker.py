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

import asyncio

import pytest
from utils.llm_data import llm_models_root

from tensorrt_llm.scaffolding import GenerationTask, TaskStatus, TRTLLMWorker


@pytest.fixture(scope="module")
def trtllm_model_path():
    return llm_models_root() / "Qwen3/Qwen3-0.6B"


def create_trtllm_worker(model_path):
    return TRTLLMWorker.init_with_new_llm(str(model_path), backend="pytorch")


def test_trtllm_worker_generation(default_prompt, trtllm_model_path):
    worker = create_trtllm_worker(trtllm_model_path)
    try:
        task = GenerationTask.create_from_prompt(default_prompt)
        task.max_tokens = 100
        status = asyncio.run(worker.run_task(task))
        assert status == TaskStatus.SUCCESS, "Generation Task is not successful with TRTLLMWorker"
    finally:
        worker.shutdown()
