# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_llm.sampling_params import SamplingParams

from .llm_test_utils import global_kvcache_config, llm_test_harness, prompts
from .model_paths import llama_model_path


def run_llm_with_postprocess_parallel(tp_size: int = 1):
    sampling_params = SamplingParams(max_tokens=6)

    postproc_settings = dict(num_postprocess_workers=2, postprocess_tokenizer_dir=llama_model_path)

    llm_test_harness(
        llama_model_path,
        prompts,
        ["D E F G H I J K"],
        sampling_params=sampling_params,
        kv_cache_config=global_kvcache_config,
        tensor_parallel_size=tp_size,
        **postproc_settings,
    )
