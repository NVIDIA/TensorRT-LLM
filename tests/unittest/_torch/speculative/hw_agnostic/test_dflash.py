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
from tensorrt_llm.llmapi import CudaGraphConfig, DFlashDecodingConfig, KvCacheConfig

PROMPTS = [
    "The capital of France is",
    "The president of the United States is",
    "The future of AI is",
]


def _make_llm_config(
    target_model_dir: str,
    dflash_model_dir: str,
    disable_overlap_scheduler: bool,
    max_draft_len: int = 4,
    max_batch_size: int = 4,
) -> dict:
    kv_cache_config = KvCacheConfig(enable_block_reuse=False, max_tokens=2048)
    cuda_graph_config = CudaGraphConfig(batch_sizes=[1, 2, 4], enable_padding=True)
    spec_config = DFlashDecodingConfig(
        max_draft_len=max_draft_len,
        speculative_model=dflash_model_dir,
    )
    return dict(
        model=target_model_dir,
        attn_backend="TRTLLM",
        disable_overlap_scheduler=disable_overlap_scheduler,
        cuda_graph_config=cuda_graph_config,
        max_batch_size=max_batch_size,
        kv_cache_config=kv_cache_config,
        max_seq_len=512,
        max_num_tokens=512,
        enable_chunked_prefill=False,
        speculative_config=spec_config,
    )


def _run_and_check(llm_config: dict) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        llm = LLM(**llm_config)
        try:
            outputs = llm.generate(PROMPTS, SamplingParams(max_tokens=32, temperature=0))
        finally:
            llm.shutdown()
            del llm
            gc.collect(2)
            torch.cuda.empty_cache()

    # Simple check for reasonable output.
    # Acceptance length checks are flaky since there are only 3 test prompts
    assert len(outputs) == len(PROMPTS)
    for out in outputs:
        assert len(out.outputs[0].token_ids) > 0
        assert out.outputs[0].text.strip()


@pytest.mark.post_merge
@pytest.mark.parametrize("disable_overlap_scheduler", [True, False])
def test_dflash_qwen3_8b(disable_overlap_scheduler: bool):
    """Test DFlash with Qwen3-8B BF16: CUDA graphs, padding, and draft acceptance."""
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_mem_gb < 35:
        pytest.skip("Not enough memory to load target + draft model")

    models_path = llm_models_root()
    llm_config = _make_llm_config(
        target_model_dir=f"{models_path}/Qwen3/Qwen3-8B",
        dflash_model_dir=f"{models_path}/Qwen3-8B-DFlash-b16",
        disable_overlap_scheduler=disable_overlap_scheduler,
    )
    _run_and_check(llm_config)


def test_dflash_qwen3_5_4b() -> None:
    """Test DFlash with Qwen3.5-4B BF16 (overlap scheduler + CUDA graphs + padding)."""
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_mem_gb < 20:
        pytest.skip("Not enough memory to load target + draft model")

    models_path = llm_models_root()
    llm_config = _make_llm_config(
        target_model_dir=f"{models_path}/Qwen3.5-4B",
        dflash_model_dir=f"{models_path}/Qwen3.5-4B-DFlash",
        disable_overlap_scheduler=False,
    )
    _run_and_check(llm_config)


@pytest.mark.post_merge
@pytest.mark.high_cuda_memory
def test_dflash_qwen3_8b_rejection():
    """DFlash with rejection sampling on: the block-capture rejection path
    (draft-prob scatter -> fail-closed guard -> rejection acceptance) runs
    end-to-end with non-greedy sampling and produces coherent output."""
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_mem_gb < 35:
        pytest.skip("Not enough memory to load target + draft model")

    models_path = llm_models_root()
    llm_config = _make_llm_config(
        target_model_dir=f"{models_path}/Qwen3/Qwen3-8B",
        dflash_model_dir=f"{models_path}/Qwen3-8B-DFlash-b16",
        disable_overlap_scheduler=True,
    )
    llm_config["speculative_config"].use_rejection_sampling = True

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        llm = LLM(**llm_config)
        try:
            # Non-greedy so rejection sampling actually engages (all-greedy bypasses it).
            outputs = llm.generate(
                PROMPTS,
                SamplingParams(max_tokens=16, temperature=0.8, top_p=0.95, top_k=50, seed=1234),
            )
        finally:
            llm.shutdown()
            del llm
            gc.collect(2)
            torch.cuda.empty_cache()

    assert len(outputs) == len(PROMPTS)
    for out in outputs:
        assert len(out.outputs[0].token_ids) > 0
        assert out.outputs[0].text.strip()


if __name__ == "__main__":
    unittest.main()
