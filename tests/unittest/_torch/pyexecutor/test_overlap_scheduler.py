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

import json
import os
from pathlib import Path

import pytest
from utils.llm_data import llm_models_root

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig
from tensorrt_llm.llmapi import KvCacheConfig as TRT_KvCacheConfig
from tensorrt_llm.llmapi.llm_args import SchedulerConfig

# The LLM sizes its KV cache from the GPU's free memory, which other xdist workers would share.
pytestmark = pytest.mark.no_xdist


# A test case of mmlu_llama from lm_eval
@pytest.fixture(scope="module")
def test_case():
    with open(Path(__file__).parent / "test_overlap_scheduler_input.json") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def model_path():
    return llm_models_root() / "Qwen3/Qwen3-0.6B"


def create_llm(
    model_dir: Path,
    disable_overlap_scheduler: bool,
    scheduler_config: SchedulerConfig | None = None,
    enable_block_reuse: bool = False,
    orchestrator_type: str | None = None,
) -> LLM:
    """Create LLM with specific overlap scheduler setting."""
    if scheduler_config is None:
        scheduler_config = SchedulerConfig()
    pytorch_config: dict[str, object] = dict(
        disable_overlap_scheduler=disable_overlap_scheduler)
    if orchestrator_type is not None:
        pytorch_config["orchestrator_type"] = orchestrator_type

    trt_kv_cache_config = TRT_KvCacheConfig(
        enable_block_reuse=enable_block_reuse,
        max_tokens=2048,
    )

    return LLM(
        model=str(model_dir),
        tensor_parallel_size=1,
        trust_remote_code=True,
        enable_chunked_prefill=True,
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 2, 4]),
        **pytorch_config,
        kv_cache_config=trt_kv_cache_config,
        max_batch_size=4,
        max_num_tokens=
        128,  # Only one request longer than max_num_tokens is required to test chunked prefill
        scheduler_config=scheduler_config,
    )


def _make_sampling_params(test_case: dict) -> SamplingParams:
    return SamplingParams(
        max_tokens=test_case["max_new_tokens"],
        stop=test_case["stop_words"],
        temperature=test_case["temperature"],
        top_p=test_case["top_p"],
        n=1,
        use_beam_search=True,
    )


def _ray_variant_requested(config: pytest.Config) -> bool:
    return bool(
        config.getoption("--run-ray")
        or os.environ.get("TLLM_RUN_RAY_TESTS") == "1")


@pytest.fixture(scope="module")
def non_overlap_reference_texts(
    request: pytest.FixtureRequest,
    model_path: Path,
    test_case: dict,
) -> dict[bool, list[list[str]]]:
    """Compute non-overlap reference outputs once per block-reuse setting.

    Both C++ and Python schedulers must match the same deterministic
    non-overlap reference for a given ``enable_block_reuse`` setting.
    """
    prompts = test_case["prompts"]
    orchestrator_type = "ray" if _ray_variant_requested(
        request.config) else None
    refs: dict[bool, list[list[str]]] = {}
    for enable_block_reuse in (False, True):
        with create_llm(
                model_path,
                disable_overlap_scheduler=True,
                scheduler_config=SchedulerConfig(use_python_scheduler=False),
                enable_block_reuse=enable_block_reuse,
                orchestrator_type=orchestrator_type,
        ) as llm:
            outputs = llm.generate(
                prompts,
                sampling_params=_make_sampling_params(test_case),
                use_tqdm=False,
            )
            refs[enable_block_reuse] = [[
                completion.text for completion in req_out.outputs
            ] for req_out in outputs]
    return refs


@pytest.mark.parametrize("use_python_scheduler", [False, True],
                         ids=["cpp_scheduler", "python_scheduler"])
@pytest.mark.parametrize("enable_block_reuse", [False, True],
                         ids=["no_reuse", "block_reuse"])
@pytest.mark.high_cuda_memory
@pytest.mark.mpi_ray_parity
def test_overlap_scheduler_consistency(
    model_path: Path,
    test_case: dict,
    non_overlap_reference_texts: dict[bool, list[list[str]]],
    use_python_scheduler: bool,
    enable_block_reuse: bool,
) -> None:
    scheduler_config = SchedulerConfig(
        use_python_scheduler=use_python_scheduler)
    prompts = test_case["prompts"]

    # Test with overlap scheduler enabled
    with create_llm(
            model_path,
            disable_overlap_scheduler=False,
            scheduler_config=scheduler_config,
            enable_block_reuse=enable_block_reuse,
    ) as llm:
        outputs_with_overlap = llm.generate(
            prompts,
            sampling_params=_make_sampling_params(test_case),
            use_tqdm=False,
        )
        texts_with_overlap = [[
            completion.text for completion in req_out.outputs
        ] for req_out in outputs_with_overlap]

    # Verify outputs are consistent with the shared non-overlap reference
    for with_overlap, without_overlap in zip(
            texts_with_overlap,
            non_overlap_reference_texts[enable_block_reuse],
            strict=True):
        assert with_overlap == without_overlap


@pytest.mark.high_cuda_memory
@pytest.mark.mpi_ray_parity
def test_overlap_scheduler_block_reuse_cache_hit(model_path: Path,
                                                 test_case: dict) -> None:
    """Verify that blocks are actually reused when sending the same prompt
    twice with the overlap scheduler enabled. Uses a single prompt to avoid
    batch-internal cache hits that could make the cold-cache check flaky."""
    prompt = test_case["prompts"][0]

    with create_llm(
            model_path,
            disable_overlap_scheduler=False,
            enable_block_reuse=True,
    ) as llm:
        output_first = llm.generate(
            [prompt],
            sampling_params=_make_sampling_params(test_case),
            use_tqdm=False,
        )[0]
        assert output_first.cached_tokens == 0, (
            "First pass should have no cached tokens (cold cache)")

        output_second = llm.generate(
            [prompt],
            sampling_params=_make_sampling_params(test_case),
            use_tqdm=False,
        )[0]
        assert output_second.cached_tokens > 0, "Second pass should reuse cached blocks"
