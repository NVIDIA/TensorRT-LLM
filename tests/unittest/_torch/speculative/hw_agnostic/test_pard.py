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

import gc
import unittest

import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, PARDDecodingConfig


@pytest.mark.parametrize("disable_overlap_scheduler", [True, False])
def test_pard(disable_overlap_scheduler: bool):
    """Test PARD speculative decoding with CUDA graph support.

    This test verifies that PARD (Parallel Draft) speculative decoding works
    correctly with CUDA graphs and padding enabled.
    """
    attn_backend = "TRTLLM"
    enable_block_reuse = False
    enable_chunked_prefill = False

    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_mem_gb < 35:
        pytest.skip("Not enough memory to load target + draft model")

    models_path = llm_models_root()
    pard_model_dir = f"{models_path}/PARD-Llama-3.2-1B"
    target_model_dir = f"{models_path}/llama-3.1-model/Llama-3.1-8B-Instruct"

    # Test with 3 requests and max_batch_size=4 to trigger padding
    max_batch_size = 4
    max_draft_len = 4
    kv_cache_config = KvCacheConfig(enable_block_reuse=enable_block_reuse, max_tokens=2048)
    cuda_graph_config = CudaGraphConfig(batch_sizes=[1, 2, 4], enable_padding=True)

    llm_common_config = dict(
        model=target_model_dir,
        attn_backend=attn_backend,
        disable_overlap_scheduler=disable_overlap_scheduler,
        cuda_graph_config=cuda_graph_config,
        max_batch_size=max_batch_size,
        kv_cache_config=kv_cache_config,
        max_seq_len=512,
        max_num_tokens=512,
        enable_chunked_prefill=enable_chunked_prefill,
    )

    spec_config = PARDDecodingConfig(
        max_draft_len=max_draft_len,
        speculative_model=pard_model_dir,
    )

    # Create the LLM instance
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        llm_spec = LLM(**llm_common_config, speculative_config=spec_config)

        prompts = [
            "The capital of France is",
            "The president of the United States is",
            "The future of AI is",
        ]

        sampling_params = SamplingParams(max_tokens=32, temperature=0)
        try:
            outputs = llm_spec.generate(prompts, sampling_params)
        finally:
            llm_spec.shutdown()
            del llm_spec
            gc.collect(2)
            torch.cuda.empty_cache()

    assert len(outputs) == len(prompts)
    for out in outputs:
        assert len(out.outputs[0].token_ids) > 0
        assert out.outputs[0].text.strip()


@pytest.mark.high_cuda_memory
def test_pard_rejection():
    """PARD with rejection sampling on: the block-capture rejection path
    (draft-prob scatter -> fail-closed guard -> rejection acceptance) runs
    end-to-end with non-greedy sampling and produces coherent output."""
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_mem_gb < 35:
        pytest.skip("Not enough memory to load target + draft model")

    models_path = llm_models_root()
    pard_model_dir = f"{models_path}/PARD-Llama-3.2-1B"
    target_model_dir = f"{models_path}/llama-3.1-model/Llama-3.1-8B-Instruct"

    spec_config = PARDDecodingConfig(
        max_draft_len=4,
        speculative_model=pard_model_dir,
        use_rejection_sampling=True,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        llm_spec = LLM(
            model=target_model_dir,
            attn_backend="TRTLLM",
            disable_overlap_scheduler=True,
            cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 2], enable_padding=True),
            max_batch_size=2,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, max_tokens=2048),
            max_seq_len=512,
            max_num_tokens=512,
            speculative_config=spec_config,
        )
        prompts = [
            "The capital of France is",
            "The president of the United States is",
        ]
        # Non-greedy so rejection sampling actually engages (all-greedy bypasses it).
        sampling_params = SamplingParams(
            max_tokens=16, temperature=0.8, top_p=0.95, top_k=50, seed=1234
        )
        try:
            outputs = llm_spec.generate(prompts, sampling_params)
        finally:
            llm_spec.shutdown()
            del llm_spec
            gc.collect(2)
            torch.cuda.empty_cache()

    assert len(outputs) == len(prompts)
    for out in outputs:
        assert len(out.outputs[0].token_ids) > 0
        assert out.outputs[0].text.strip()


if __name__ == "__main__":
    unittest.main()
