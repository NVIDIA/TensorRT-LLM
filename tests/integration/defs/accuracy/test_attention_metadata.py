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
"""Check prefill and decode with both attention metadata versions."""

from copy import deepcopy
from pathlib import Path
from typing import Literal

import pytest
from _pytest.mark import ParameterSet
from test_common.grouped_test_utils import preserve_worker_env

from ..conftest import llm_models_root, skip_no_sm100f, skip_pre_hopper


def _case(
    model_dir: str,
    tp_size: int,
    *,
    case_id: str | None = None,
    min_memory_mib: int = 140000,
    gpu: pytest.MarkDecorator = skip_no_sm100f,
    kv_cache: dict[str, object] | None = None,
    **options: object,
) -> ParameterSet:
    options["kv_cache_config"] = {
        "enable_block_reuse": False,
        "free_gpu_memory_fraction": 0.25,
        **(kv_cache or {}),
    }
    return pytest.param(
        model_dir,
        tp_size,
        options,
        id=case_id or model_dir,
        marks=[
            gpu,
            pytest.mark.skip_less_mpi_world_size(tp_size),
            pytest.mark.skip_less_device_memory(min_memory_mib),
        ],
    )


@pytest.mark.private_mpi_session
@pytest.mark.parametrize("metadata_version", ["v1", "v2"])
@pytest.mark.parametrize(
    "model_dir,tp_size,options",
    [
        _case("Qwen3/Qwen3-8B", 1, case_id="Qwen3-8B", min_memory_mib=40000, gpu=skip_pre_hopper),
        _case(
            "NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
            1,
            case_id="Nemotron-3-Nano",
            min_memory_mib=40000,
            gpu=skip_pre_hopper,
            kv_cache={"mamba_ssm_cache_dtype": "float32"},
        ),
        _case(
            "DeepSeek-V3-Lite/bf16",
            1,
            case_id="DeepSeek-V3-Lite",
            min_memory_mib=60000,
            speculative_config={"decoding_type": "MTP", "max_draft_len": 2},
        ),
        _case(
            "Qwen3-Next/Qwen3-Next-80B-A3B-Instruct",
            2,
            case_id="Qwen3-Next",
            moe_config={"tactic": "trtllm_gen"},
            speculative_config={
                "decoding_type": "MTP",
                "max_draft_len": 3,
                "moe_tactic": "trtllm_gen",
            },
        ),
        _case(
            "GLM-4.5-Air",
            4,
            moe_config={"tactic": "cutlass"},
            speculative_config={"decoding_type": "MTP", "max_draft_len": 1},
        ),
        _case(
            "DeepSeek-V4-Flash",
            4,
            kv_cache={"dtype": "fp8"},
            moe_config={"tactic": "trtllm_gen"},
            speculative_config={"decoding_type": "MTP", "max_draft_len": 1},
        ),
        _case(
            "DeepSeek-V4-Pro",
            8,
            custom_tokenizer="deepseek_v4",
            enable_attention_dp=True,
            kv_cache={"dtype": "fp8", "tokens_per_block": 128},
            moe_config={"tactic": "trtllm_gen"},
            speculative_config={"decoding_type": "MTP", "max_draft_len": 1},
        ),
        _case(
            "DeepSeek-V4.1-Flash",
            4,
            custom_tokenizer="deepseek_v41",
            trust_remote_code=True,
            enable_chunked_prefill=True,
            kv_cache={"dtype": "fp8", "tokens_per_block": 128, "enable_swa_scratch_reuse": False},
            sparse_attention_config={"algorithm": "csa2"},
        ),
        _case(
            "Kimi-K3",
            8,
            min_memory_mib=200000,
            trust_remote_code=True,
            enable_chunked_prefill=True,
            kv_cache={"tokens_per_block": 64},
            moe_config={"max_num_tokens": 33024, "use_low_precision_moe_combine": True},
        ),
        *[
            _case(
                "MiniMax-M3-MXFP8",
                4,
                case_id=f"MiniMax-M3-{implementation}",
                trust_remote_code=True,
                sparse_attention_config={
                    "algorithm": "minimax_m3",
                    "implementation": implementation,
                },
            )
            for implementation in ("triton", "msa")
        ],
    ],
)
def test_attention_metadata(
    model_dir: str,
    tp_size: int,
    options: dict[str, object],
    metadata_version: Literal["v1", "v2"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that each row retains its own continuation when batch size changes."""
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm._torch.attention.metadata.base import ATTENTION_METADATA_VERSION_ENV

    model_path = Path(llm_models_root()) / model_dir
    if model_dir == "GLM-4.5-Air" and not model_path.is_dir():
        pytest.skip(f"Missing optional checkpoint {model_path}")

    kwargs = deepcopy(options)
    if model_dir == "DeepSeek-V4.1-Flash":
        kwargs["speculative_config"] = {
            "decoding_type": "DSpark",
            "max_draft_len": 5,
            "speculative_model": str(model_path),
        }

    monkeypatch.setenv(ATTENTION_METADATA_VERSION_ENV, metadata_version)
    with (
        preserve_worker_env(tp_size, ATTENTION_METADATA_VERSION_ENV),
        LLM(
            model_path,
            env_overrides={ATTENTION_METADATA_VERSION_ENV: metadata_version},
            modeling_v2="off",
            tensor_parallel_size=tp_size,
            moe_expert_parallel_size=tp_size,
            max_batch_size=2,
            max_seq_len=2048,
            max_num_tokens=4096,
            cuda_graph_config={"batch_sizes": [1, 2], "enable_padding": True},
            **kwargs,
        ) as llm,
    ):
        # Check the first cycle of each continuation. Later tokens can differ across batch sizes.
        short = "red green blue"
        long = "one two three"
        sampling = SamplingParams(temperature=0, max_tokens=8)
        for rows in ([(short, 8), (long, 100)], [(long, 100)]):
            prompts = [" ".join([pattern] * count) for pattern, count in rows]
            outputs = llm.generate(prompts, sampling, use_tqdm=False)
            for result, (pattern, _) in zip(outputs, rows, strict=True):
                assert result.outputs[0].text.split()[:3] == pattern.split()
