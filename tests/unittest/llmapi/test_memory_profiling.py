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

import pytest
import torch
from PIL import Image
from transformers import AutoProcessor

from tensorrt_llm import LLM
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.py_executor_creator import \
    create_py_executor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm.llmapi import (CapacitySchedulerPolicy, DynamicBatchConfig,
                                 SamplingParams, SchedulerConfig)
from tensorrt_llm.llmapi.llm_args import (CudaGraphConfig, ExecutorMemoryType,
                                          KvCacheConfig, SleepConfig,
                                          TorchLlmArgs)

# isort: off
from .model_paths import get_model_path
# isort: on

pytestmark = pytest.mark.threadleak(enabled=False)


def test_profile_kvcache():
    kv_cache_config = KvCacheConfig(enable_block_reuse=False,
                                    free_gpu_memory_fraction=0.9)
    cuda_graph_config = CudaGraphConfig(max_batch_size=512)
    VLM_MODEL = "Qwen3/Qwen3-VL-2B-Instruct"
    VLM_MODEL_PATH = get_model_path(VLM_MODEL)

    dynamic_batch_config = DynamicBatchConfig(
        enable_batch_size_tuning=True,
        enable_max_num_tokens_tuning=False,
        dynamic_batch_moving_average_window=128)
    scheduler_config = SchedulerConfig(
        capacity_scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        dynamic_batch_config=dynamic_batch_config,
    )
    backend = "pytorch"
    llm_args = {
        "model": VLM_MODEL,
        "scheduler_config": scheduler_config,
        "tokenizer": None,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "moe_expert_parallel_size": None,
        "gpus_per_node": 1,
        "trust_remote_code": False,
        "max_num_tokens": 16384,
        "max_beam_width": 1,
        "kv_cache_config": kv_cache_config,
        "backend": backend,
        "num_postprocess_workers": 0,
        "postprocess_tokenizer_dir": VLM_MODEL,
        "reasoning_parser": None,
        "cuda_graph_config": cuda_graph_config,
    }

    torchllm_args = TorchLlmArgs(**llm_args)

    profiling_data = {"enable_mm_reqs": True}
    py_executor = create_py_executor(llm_args=torchllm_args,
                                     checkpoint_dir=VLM_MODEL_PATH,
                                     profiling_stage_data=profiling_data)
    vlm_activation_bytes_with_mm_reqs = profiling_data["activation_bytes"]
    py_executor.shutdown()
    torch.cuda.empty_cache()

    profiling_data = {"enable_mm_reqs": False}
    torchllm_args = TorchLlmArgs(**llm_args)
    py_executor_2 = create_py_executor(llm_args=torchllm_args,
                                       checkpoint_dir=VLM_MODEL_PATH,
                                       profiling_stage_data=profiling_data)
    vlm_activation_bytes_no_mm_reqs = profiling_data["activation_bytes"]
    py_executor_2.shutdown()
    torch.cuda.empty_cache()

    assert vlm_activation_bytes_with_mm_reqs > vlm_activation_bytes_no_mm_reqs, f"Activation bytes should be higher with mm reqs, but got {vlm_activation_bytes_with_mm_reqs} for mm reqs and {vlm_activation_bytes_no_mm_reqs} without mm reqs"


def test_multimodal_encoder_profile_survives_release_resume():
    """Keep multimodal startup buffers usable after releasing their memory tag."""
    model_path = get_model_path("Qwen3/Qwen3-VL-2B-Instruct")
    processor = AutoProcessor.from_pretrained(model_path)
    prompt = processor.apply_chat_template(
        [{
            "role":
            "user",
            "content": [{
                "type": "image"
            }, {
                "type": "text",
                "text": "Describe this image briefly."
            }],
        }],
        tokenize=False,
        add_generation_prompt=True,
    )
    sampling_params = SamplingParams(max_tokens=8, temperature=0)
    with Image.new("RGB", (32, 32), color=(0, 64, 128)) as image, LLM(
            model_path,
            max_batch_size=1,
            max_num_tokens=128,
            max_seq_len=2048,
            cuda_graph_config=CudaGraphConfig(max_batch_size=1),
            kv_cache_config=KvCacheConfig(max_tokens=4096,
                                          free_gpu_memory_fraction=0.3,
                                          enable_block_reuse=False),
            sleep_config=SleepConfig(),
    ) as llm:
        request = {"prompt": prompt, "multi_modal_data": {"image": [image]}}
        expected = llm.generate([request],
                                sampling_params)[0].outputs[0].token_ids
        assert expected
        llm.release([ExecutorMemoryType.MODEL_EXTRA])
        try:
            status = llm.get_memory_status()
            assert status.state == "parked"
            assert status.parked_tags == [ExecutorMemoryType.MODEL_EXTRA]
        finally:
            llm.resume()
        actual = llm.generate([request],
                              sampling_params)[0].outputs[0].token_ids
        assert actual == expected
        assert llm.get_memory_status().state == "running"


def test_pyexecutor_and_kvcache_share_execution_stream():
    """Test that PyExecutor and KVCacheManager share the same execution_stream.

    The execution_stream is created once in create_py_executor and passed to:
    - KVCacheManager (via KvCacheCreator -> _create_kv_cache_manager)
    - PyExecutor (via create_py_executor_instance)

    Both components must use the same stream for proper synchronization.
    """
    MODEL = "Qwen3/Qwen3-0.6B"
    MODEL_PATH = get_model_path(MODEL)

    kv_cache_config = KvCacheConfig(enable_block_reuse=False,
                                    free_gpu_memory_fraction=0.5)

    scheduler_config = SchedulerConfig(
        capacity_scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT, )
    backend = "pytorch"
    llm_args = {
        "model": MODEL,
        "scheduler_config": scheduler_config,
        "tokenizer": None,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "moe_expert_parallel_size": None,
        "gpus_per_node": 1,
        "trust_remote_code": False,
        "max_num_tokens": 4096,
        "max_beam_width": 1,
        "kv_cache_config": kv_cache_config,
        "backend": backend,
        "num_postprocess_workers": 0,
        "postprocess_tokenizer_dir": MODEL,
        "reasoning_parser": None,
    }

    torchllm_args = TorchLlmArgs(**llm_args)

    py_executor = create_py_executor(llm_args=torchllm_args,
                                     checkpoint_dir=MODEL_PATH)

    # Get the KVCacheManager from the resource manager
    assert isinstance(py_executor, PyExecutor)
    kv_cache_manager = py_executor.resource_manager.get_resource_manager(
        ResourceManagerType.KV_CACHE_MANAGER)

    # Verify both PyExecutor and KVCacheManager have execution_stream
    assert py_executor.execution_stream is not None, \
        "PyExecutor should have an execution_stream"
    assert kv_cache_manager is not None, \
        "KVCacheManager should exist in resource_manager"
    assert hasattr(kv_cache_manager, '_stream'), \
        "KVCacheManager should have _stream attribute"

    # Verify they share the same CUDA stream pointer
    assert py_executor.execution_stream.cuda_stream == kv_cache_manager._stream.cuda_stream, \
        f"PyExecutor.execution_stream ({py_executor.execution_stream.cuda_stream}) " \
        f"should have the same cuda_stream pointer as KVCacheManager._stream ({kv_cache_manager._stream.cuda_stream})"

    # Verify they are the exact same stream object
    assert py_executor.execution_stream is kv_cache_manager._stream, \
        "PyExecutor.execution_stream and KVCacheManager._stream should be the exact same stream object"

    py_executor.shutdown()
    torch.cuda.empty_cache()
