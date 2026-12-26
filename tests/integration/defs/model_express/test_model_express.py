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
"""Real-GPU ModelExpress donor/receiver qualification tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from defs.conftest import skip_no_hopper
from defs.model_express.mx_harness import (
    ROLES,
    MxE2ECase,
    MxRunLayout,
    archive_run_artifacts,
    assert_moe_partition,
    assert_probe_payload,
    assert_transfer_evidence,
    assert_transfer_within_manifests,
    assert_weight_manifests,
    build_canonical_snapshot,
    build_metadata_only_snapshot,
    collect_available_manifests,
    collect_available_payloads,
    collect_weight_manifests,
    donor_session,
    load_payload,
    log_tail,
    model_worker_args,
    moe_worker_args,
    mx_metadata_ports,
    probe_worker_args,
    report_timings,
    require_mx_environment,
    resolve_model_path,
    run_worker,
    worker_command,
    worker_environment,
)
from tensorrt_llm._torch.weight_sharing import ArtifactIdentity

_MX_CASES = (
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_LLAMA_MODEL",
            default_model_subdir="llama-models-v2/TinyLlama-1.1B-Chat-v1.0",
            repository_cache_prefix="models--trtllm-mx-e2e--llama-tp1",
            tp_size=1,
        ),
        id="llama-bf16-tp1",
        marks=pytest.mark.skip_less_device(2),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_LLAMA_MODEL",
            default_model_subdir="llama-models-v2/TinyLlama-1.1B-Chat-v1.0",
            repository_cache_prefix="models--trtllm-mx-e2e--llama-tp2",
            tp_size=2,
        ),
        id="llama-bf16-tp2",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN2_MODEL",
            default_model_subdir="Qwen2-7B-Instruct",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen2-tp1",
            tp_size=1,
        ),
        id="qwen2-bf16-tp1",
        marks=pytest.mark.skip_less_device(2),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN2_MODEL",
            default_model_subdir="Qwen2-7B-Instruct",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen2-tp2",
            tp_size=2,
        ),
        id="qwen2-bf16-tp2",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_MODEL",
            default_model_subdir="Qwen3/Qwen3-8B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3-tp1",
            tp_size=1,
        ),
        id="qwen3-bf16-tp1",
        marks=pytest.mark.skip_less_device(2),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_MODEL",
            default_model_subdir="Qwen3/Qwen3-8B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3-tp2",
            tp_size=2,
        ),
        id="qwen3-bf16-tp2",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_FP8_MODEL",
            default_model_subdir="Qwen3/Qwen3-8B-FP8",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3-fp8-block-tp1",
            tp_size=1,
        ),
        id="qwen3-fp8-block-tp1",
        marks=[pytest.mark.skip_less_device(2), skip_no_hopper],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_FP8_MODEL",
            default_model_subdir="Qwen3/Qwen3-8B-FP8",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3-fp8-block-tp2",
            tp_size=2,
        ),
        id="qwen3-fp8-block-tp2",
        marks=[pytest.mark.skip_less_device(4), skip_no_hopper],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_TIED_MODEL",
            default_model_subdir="Qwen3/Qwen3-4B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3-tied-tp1",
            tp_size=1,
        ),
        id="qwen3-tied-bf16-tp1",
        marks=pytest.mark.skip_less_device(2),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_TIED_MODEL",
            default_model_subdir="Qwen3/Qwen3-4B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3-tied-tp2",
            tp_size=2,
        ),
        id="qwen3-tied-bf16-tp2",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_MISTRAL_MODEL",
            default_model_subdir="Mistral-7B-Instruct-v0.3",
            repository_cache_prefix="models--trtllm-mx-e2e--mistral-tp1",
            tp_size=1,
        ),
        id="mistral-bf16-tp1",
        marks=pytest.mark.skip_less_device(2),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_MISTRAL_MODEL",
            default_model_subdir="Mistral-7B-Instruct-v0.3",
            repository_cache_prefix="models--trtllm-mx-e2e--mistral-tp2",
            tp_size=2,
        ),
        id="mistral-bf16-tp2",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_PHI3_MODEL",
            default_model_subdir="Phi-4",
            repository_cache_prefix="models--trtllm-mx-e2e--phi3-tp1",
            tp_size=1,
        ),
        id="phi3-bf16-tp1",
        marks=pytest.mark.skip_less_device(2),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_PHI3_MODEL",
            default_model_subdir="Phi-4",
            repository_cache_prefix="models--trtllm-mx-e2e--phi3-tp2",
            tp_size=2,
        ),
        id="phi3-bf16-tp2",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_5_MODEL",
            default_model_subdir="Qwen3.5-9B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3_5-tp1",
            tp_size=1,
            probe="image",
        ),
        id="qwen3_5-bf16-tp1",
        marks=pytest.mark.skip_less_device(2),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_5_MODEL",
            default_model_subdir="Qwen3.5-9B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3_5-tp2",
            tp_size=2,
            probe="image",
        ),
        id="qwen3_5-bf16-tp2",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_MOE_MODEL",
            default_model_subdir="Qwen3/Qwen3-30B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3-moe-tp1",
            tp_size=1,
            moe_disable_finalize_fusion=True,
        ),
        id="qwen3-moe-bf16-tp1",
        # Each role holds all of the roughly 57 GiB of BF16 weights on one GPU.
        marks=[pytest.mark.skip_less_device(2), pytest.mark.skip_less_device_memory(80000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_MOE_MODEL",
            default_model_subdir="Qwen3/Qwen3-30B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3-moe-tp2",
            tp_size=2,
            moe_disable_finalize_fusion=True,
        ),
        id="qwen3-moe-bf16-tp2",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_MOE_MODEL",
            default_model_subdir="Qwen3/Qwen3-30B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3-moe-tp2-ep2",
            tp_size=2,
            moe_ep_size=2,
            moe_disable_finalize_fusion=True,
        ),
        id="qwen3-moe-bf16-tp2-ep2",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_DEEPSEEK_V3_MODEL",
            default_model_subdir="DeepSeek-V3-Lite/bf16",
            repository_cache_prefix="models--trtllm-mx-e2e--deepseek-v3-tp1",
            tp_size=1,
            moe_disable_finalize_fusion=True,
        ),
        id="deepseek-v3-bf16-tp1",
        # Each role holds roughly 51 GiB (54 GB) of BF16 weights on one GPU; memory
        # profiling peaks at about 53 GiB.
        marks=[pytest.mark.skip_less_device(2), pytest.mark.skip_less_device_memory(80000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_DEEPSEEK_V3_MODEL",
            default_model_subdir="DeepSeek-V3-Lite/bf16",
            repository_cache_prefix="models--trtllm-mx-e2e--deepseek-v3-tp2",
            tp_size=2,
            moe_disable_finalize_fusion=True,
        ),
        id="deepseek-v3-bf16-tp2",
        # Each role holds roughly 26 GiB of BF16 weights per GPU.
        marks=[pytest.mark.skip_less_device(4), pytest.mark.skip_less_device_memory(40000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_DEEPSEEK_V3_MODEL",
            default_model_subdir="DeepSeek-V3-Lite/bf16",
            repository_cache_prefix="models--trtllm-mx-e2e--deepseek-v3-tp2-ep2",
            tp_size=2,
            moe_ep_size=2,
            moe_disable_finalize_fusion=True,
        ),
        id="deepseek-v3-bf16-tp2-ep2",
        # Each role holds roughly 26 GiB of BF16 weights per GPU.
        marks=[pytest.mark.skip_less_device(4), pytest.mark.skip_less_device_memory(40000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_5_MOE_MODEL",
            default_model_subdir="Qwen3.5-35B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3_5-moe-tp1",
            tp_size=1,
            probe="image",
            moe_disable_finalize_fusion=True,
        ),
        id="qwen3_5-moe-bf16-tp1",
        # Each role holds all of the roughly 66 GiB of BF16 weights on one GPU, and
        # memory profiling peaks near 71 GiB.
        marks=[pytest.mark.skip_less_device(2), pytest.mark.skip_less_device_memory(80000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_5_MOE_MODEL",
            default_model_subdir="Qwen3.5-35B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3_5-moe-tp2",
            tp_size=2,
            probe="image",
            moe_disable_finalize_fusion=True,
        ),
        id="qwen3_5-moe-bf16-tp2",
        # Each role holds roughly 33 GiB of BF16 weights per GPU.
        marks=[pytest.mark.skip_less_device(4), pytest.mark.skip_less_device_memory(45000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_5_MOE_MODEL",
            default_model_subdir="Qwen3.5-35B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3_5-moe-tp2-ep2",
            tp_size=2,
            moe_ep_size=2,
            probe="image",
            moe_disable_finalize_fusion=True,
        ),
        id="qwen3_5-moe-bf16-tp2-ep2",
        # Each role holds roughly 33 GiB of BF16 weights per GPU.
        marks=[pytest.mark.skip_less_device(4), pytest.mark.skip_less_device_memory(45000)],
    ),
    # The TP=4 rows qualify the three MoE partitions of TP=4. Each role holds
    # roughly 17 GiB of BF16 weights per GPU, and with two KV heads each KV
    # head sits on two ranks.
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_5_MOE_MODEL",
            default_model_subdir="Qwen3.5-35B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3_5-moe-tp4",
            tp_size=4,
            probe="image",
            moe_disable_finalize_fusion=True,
        ),
        id="qwen3_5-moe-bf16-tp4",
        # MoE TP=4.
        marks=[pytest.mark.skip_less_device(8), pytest.mark.skip_less_device_memory(25000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_5_MOE_MODEL",
            default_model_subdir="Qwen3.5-35B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3_5-moe-tp4-ep2",
            tp_size=4,
            moe_ep_size=2,
            probe="image",
            moe_disable_finalize_fusion=True,
        ),
        id="qwen3_5-moe-bf16-tp4-ep2",
        # MoE TP=2 x MoE EP=2.
        marks=[pytest.mark.skip_less_device(8), pytest.mark.skip_less_device_memory(25000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_5_MOE_MODEL",
            default_model_subdir="Qwen3.5-35B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3_5-moe-tp4-ep4",
            tp_size=4,
            moe_ep_size=4,
            probe="image",
            moe_disable_finalize_fusion=True,
        ),
        id="qwen3_5-moe-bf16-tp4-ep4",
        # MoE EP=4.
        marks=[pytest.mark.skip_less_device(8), pytest.mark.skip_less_device_memory(25000)],
    ),
    # GLM-5-FP8 needs eight H200 GPUs per instance, so every role loads only the
    # first four of its 78 decoder layers: the three dense layers and one MoE layer.
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_GLM5_MODEL",
            default_model_subdir="GLM-5-FP8",
            repository_cache_prefix="models--trtllm-mx-e2e--glm5-fp8-block-tp1",
            tp_size=1,
            moe_disable_finalize_fusion=True,
            model_kwargs={"num_hidden_layers": 4},
        ),
        id="glm5-fp8-block-tp1",
        # Each role holds about 16 GiB on one GPU.
        marks=[pytest.mark.skip_less_device(2), skip_no_hopper],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_GLM5_MODEL",
            default_model_subdir="GLM-5-FP8",
            repository_cache_prefix="models--trtllm-mx-e2e--glm5-fp8-block-tp2",
            tp_size=2,
            moe_disable_finalize_fusion=True,
            model_kwargs={"num_hidden_layers": 4},
        ),
        id="glm5-fp8-block-tp2",
        # Each role holds about 10 GiB per GPU.
        marks=[pytest.mark.skip_less_device(4), skip_no_hopper],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_GLM5_MODEL",
            default_model_subdir="GLM-5-FP8",
            repository_cache_prefix="models--trtllm-mx-e2e--glm5-fp8-block-tp2-ep2",
            tp_size=2,
            moe_ep_size=2,
            moe_disable_finalize_fusion=True,
            model_kwargs={"num_hidden_layers": 4},
        ),
        id="glm5-fp8-block-tp2-ep2",
        # Each role holds about 10 GiB per GPU.
        marks=[pytest.mark.skip_less_device(4), skip_no_hopper],
    ),
    # DeepSeek-V4-Flash does not fit one Hopper GPU, so every role loads only the
    # first four of its 43 decoder layers. They hold every layer type: two
    # window-only layers, one with compression ratio 4 and an indexer, and one
    # with compression ratio 128. The first three layers route by hash. The
    # 129-token prompt makes the ratio-128 layer write and read a compressed KV
    # entry, which the short prompts never reach.
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_DEEPSEEK_V4_MODEL",
            default_model_subdir="DeepSeek-V4-Flash",
            repository_cache_prefix="models--trtllm-mx-e2e--deepseek-v4-mxfp4-tp1",
            tp_size=1,
            moe_disable_finalize_fusion=True,
            model_kwargs={"num_hidden_layers": 4},
            long_prompt_tokens=129,
        ),
        id="deepseek-v4-mxfp4-tp1",
        # Each role holds about 15 GiB on one GPU.
        marks=[pytest.mark.skip_less_device(2), skip_no_hopper],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_DEEPSEEK_V4_MODEL",
            default_model_subdir="DeepSeek-V4-Flash",
            repository_cache_prefix="models--trtllm-mx-e2e--deepseek-v4-mxfp4-tp2",
            tp_size=2,
            moe_disable_finalize_fusion=True,
            model_kwargs={"num_hidden_layers": 4},
            long_prompt_tokens=129,
        ),
        id="deepseek-v4-mxfp4-tp2",
        # Each role holds about 8 GiB per GPU.
        marks=[pytest.mark.skip_less_device(4), skip_no_hopper],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_DEEPSEEK_V4_MODEL",
            default_model_subdir="DeepSeek-V4-Flash",
            repository_cache_prefix="models--trtllm-mx-e2e--deepseek-v4-mxfp4-tp2-ep2",
            tp_size=2,
            moe_ep_size=2,
            moe_disable_finalize_fusion=True,
            model_kwargs={"num_hidden_layers": 4},
            long_prompt_tokens=129,
        ),
        id="deepseek-v4-mxfp4-tp2-ep2",
        # Each role holds about 8 GiB per GPU.
        marks=[pytest.mark.skip_less_device(4), skip_no_hopper],
    ),
    # Qwen4-35B-A3B and Qwen3.8-Flash-Next load as the same Qwen4Exp root. Every role
    # loads only the first four decoder layers: three Gated DeltaNet layers and one QSA
    # full-attention layer, with the PLE table on layer 1. The override sets the layer
    # count and the layer types of `text_config`. The image probe runs the vision encoder.
    # Qwen4-35B-A3B gives the TP=1 and TP=2 rows, which fit H100.
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN4_35B_MODEL",
            default_model_subdir="Qwen4-35B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen4-35b-tp1",
            tp_size=1,
            probe="image",
            moe_disable_finalize_fusion=True,
            model_kwargs={
                "text_config": {
                    "num_hidden_layers": 4,
                    "layer_types": [
                        "linear_attention",
                        "linear_attention",
                        "linear_attention",
                        "full_attention",
                    ],
                }
            },
        ),
        id="qwen4-35b-bf16-tp1",
        # Each role holds about 50 GiB on one GPU, most of it the PLE table.
        marks=[pytest.mark.skip_less_device(2), pytest.mark.skip_less_device_memory(60000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN4_35B_MODEL",
            default_model_subdir="Qwen4-35B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen4-35b-tp2",
            tp_size=2,
            probe="image",
            moe_disable_finalize_fusion=True,
            model_kwargs={
                "text_config": {
                    "num_hidden_layers": 4,
                    "layer_types": [
                        "linear_attention",
                        "linear_attention",
                        "linear_attention",
                        "full_attention",
                    ],
                }
            },
        ),
        id="qwen4-35b-bf16-tp2",
        # Each role holds about 26 GiB per GPU.
        marks=[pytest.mark.skip_less_device(4), pytest.mark.skip_less_device_memory(40000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN4_35B_MODEL",
            default_model_subdir="Qwen4-35B-A3B",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen4-35b-tp2-ep2",
            tp_size=2,
            moe_ep_size=2,
            probe="image",
            moe_disable_finalize_fusion=True,
            model_kwargs={
                "text_config": {
                    "num_hidden_layers": 4,
                    "layer_types": [
                        "linear_attention",
                        "linear_attention",
                        "linear_attention",
                        "full_attention",
                    ],
                }
            },
        ),
        id="qwen4-35b-bf16-tp2-ep2",
        # MoE EP=2.
        marks=[pytest.mark.skip_less_device(4), pytest.mark.skip_less_device_memory(40000)],
    ),
    # Qwen3.8-Flash-Next gives the TP=4 rows. Its PLE table alone takes 102 GB, so it
    # needs TP=4 on H200, even with four layers.
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_8_FLASH_NEXT_MODEL",
            default_model_subdir="Qwen3.8-Flash-Next",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3_8-flash-next-tp4",
            tp_size=4,
            probe="image",
            moe_disable_finalize_fusion=True,
            model_kwargs={
                "text_config": {
                    "num_hidden_layers": 4,
                    "layer_types": [
                        "linear_attention",
                        "linear_attention",
                        "linear_attention",
                        "full_attention",
                    ],
                }
            },
        ),
        id="qwen3_8-flash-next-bf16-tp4",
        # Each role holds about 32 GiB per GPU, three quarters of it the PLE table.
        marks=[pytest.mark.skip_less_device(8), pytest.mark.skip_less_device_memory(50000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_8_FLASH_NEXT_MODEL",
            default_model_subdir="Qwen3.8-Flash-Next",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3_8-flash-next-tp4-ep2",
            tp_size=4,
            moe_ep_size=2,
            probe="image",
            moe_disable_finalize_fusion=True,
            model_kwargs={
                "text_config": {
                    "num_hidden_layers": 4,
                    "layer_types": [
                        "linear_attention",
                        "linear_attention",
                        "linear_attention",
                        "full_attention",
                    ],
                }
            },
        ),
        id="qwen3_8-flash-next-bf16-tp4-ep2",
        # MoE TP=2 x MoE EP=2.
        marks=[pytest.mark.skip_less_device(8), pytest.mark.skip_less_device_memory(50000)],
    ),
    pytest.param(
        MxE2ECase(
            model_env="TRTLLM_MX_QWEN3_8_FLASH_NEXT_MODEL",
            default_model_subdir="Qwen3.8-Flash-Next",
            repository_cache_prefix="models--trtllm-mx-e2e--qwen3_8-flash-next-tp4-ep4",
            tp_size=4,
            moe_ep_size=4,
            probe="image",
            moe_disable_finalize_fusion=True,
            model_kwargs={
                "text_config": {
                    "num_hidden_layers": 4,
                    "layer_types": [
                        "linear_attention",
                        "linear_attention",
                        "linear_attention",
                        "full_attention",
                    ],
                }
            },
        ),
        id="qwen3_8-flash-next-bf16-tp4-ep4",
        # MoE EP=4.
        marks=[pytest.mark.skip_less_device(8), pytest.mark.skip_less_device_memory(50000)],
    ),
)


@pytest.mark.parametrize("case", _MX_CASES)
def test_mx_donor_receiver(case: MxE2ECase, tmp_path: Path, output_dir, request) -> None:
    """Compare HF, MX donor, and no-weight-shards MX receiver outputs and weight manifests.

    Four checks stack up: exact greedy token equality across the roles (the
    behavioral probe), the receiver's per-rank RDMA completion records proving
    its bytes arrived through P2P, byte-exact weight manifests at the transfer
    boundary and after finalization, and a bound on each RDMA record: it may
    move no more than the distinct parameter views of its rank's transfer
    manifest, so a storage shared by several parameters, such as a tied LM
    head, crosses the wire once. For a MoE row, the final manifests must also
    show the row's MoE partition in every routed-expert tensor shape, so the
    comparisons cannot pass on an unrequested partition that all roles share.
    The timing report and the artifact archive are produced from the cleanup
    path, so `timing.json` and everything under `output_dir` (when pytest runs
    with `--output-dir`, always in CI) survive a failure with whatever the
    finished roles produced.
    """
    required_gpus = case.tp_size * 2
    mx_url, gpu_ids = require_mx_environment(required_gpus)
    model_path = resolve_model_path(case)
    timeout_s = int(os.environ.get("TRTLLM_MX_E2E_TIMEOUT_S", "1200"))
    layout = MxRunLayout(tmp_path)

    donor_snapshot = build_canonical_snapshot(case, model_path, tmp_path)
    receiver_snapshot = build_metadata_only_snapshot(donor_snapshot, tmp_path)
    donor_identity = ArtifactIdentity.from_checkpoint(donor_snapshot)
    receiver_identity = ArtifactIdentity.from_checkpoint(receiver_snapshot)
    assert donor_identity.scheme == "hf_snapshot_revision"
    assert receiver_identity == donor_identity

    donor_gpu_ids = gpu_ids[: case.tp_size]
    receiver_gpu_ids = gpu_ids[case.tp_size :]
    donor_port, receiver_port = mx_metadata_ports(case.tp_size)
    # Every role of a row gets the same probe, MoE, checkpoint config, and exact-comparison
    # attention settings.
    role_args = (
        "--exact-token-comparison",
        *probe_worker_args(case),
        *moe_worker_args(case),
        *model_worker_args(case),
    )

    try:
        # Leave donor GPUs untouched in case MPI worker teardown trails the baseline process.
        run_worker(
            worker_command(
                role="baseline",
                model_path=donor_snapshot,
                tp_size=case.tp_size,
                output_path=layout.output("baseline"),
                extra_args=role_args,
            ),
            worker_environment(
                receiver_gpu_ids, layout.transfer_logs("baseline"), layout.manifest_dir
            ),
            layout.log("baseline"),
            timeout_s,
        )

        with donor_session(
            command=worker_command(
                role="donor",
                model_path=donor_snapshot,
                tp_size=case.tp_size,
                output_path=layout.output("donor"),
                mx_url=mx_url,
                ready_file=layout.donor_ready,
                stop_file=layout.donor_stop,
                max_serve_seconds=timeout_s + 120,
                extra_args=role_args,
            ),
            environment=worker_environment(
                donor_gpu_ids,
                layout.transfer_logs("donor"),
                layout.manifest_dir,
                metadata_port=donor_port,
            ),
            log_path=layout.log("donor"),
            ready_file=layout.donor_ready,
            stop_file=layout.donor_stop,
            timeout_s=timeout_s,
        ) as donor:
            run_worker(
                worker_command(
                    role="receiver",
                    model_path=receiver_snapshot,
                    tp_size=case.tp_size,
                    output_path=layout.output("receiver"),
                    mx_url=mx_url,
                    extra_args=role_args,
                ),
                worker_environment(
                    receiver_gpu_ids,
                    layout.transfer_logs("receiver"),
                    layout.manifest_dir,
                    metadata_port=receiver_port,
                ),
                layout.log("receiver"),
                timeout_s,
            )

        assert donor.returncode == 0, (
            f"MX donor exited with status {donor.returncode}\n{log_tail(layout.log('donor'))}"
        )
        payloads = {role: load_payload(layout.output(role)) for role in ROLES}
        tokens = {role: assert_probe_payload(payloads[role], role=role) for role in ROLES}
        assert (
            payloads["baseline"]["prompt_lengths"]
            == payloads["donor"]["prompt_lengths"]
            == payloads["receiver"]["prompt_lengths"]
        )
        assert tokens["donor"] == tokens["baseline"], "MX donor tokens differ from the HF baseline"
        assert tokens["receiver"] == tokens["baseline"], (
            "MX receiver tokens differ from the HF baseline"
        )
        assert_transfer_evidence(case, layout.log("receiver"))
        manifests = collect_weight_manifests(layout.manifest_dir, case)
        assert_weight_manifests(case, manifests)
        assert_moe_partition(case, manifests, model_path)
        assert_transfer_within_manifests(case, layout.log("receiver"), manifests)
    finally:
        # Best-effort timing first so `timing.json` exists even after a worker
        # or assertion failure; then archive everything the run left behind.
        report_timings(
            case,
            collect_available_payloads(layout),
            collect_available_manifests(layout.manifest_dir),
            layout,
        )
        archive_run_artifacts(output_dir, request.node.callspec.id, layout)
