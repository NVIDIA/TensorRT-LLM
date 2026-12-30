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

import os
import sys
import tempfile

import pytest
import yaml

from .openai_server import RemoteOpenAIServer, run_command_with_output

__extra_import_path__ = [".."]
from model_paths import get_model_path
from utils.llm_data import llm_models_root


@pytest.fixture(scope="module", ids=["Qwen3/Qwen3-VL-2B-Instruct"])
def model_name():
    return "Qwen3/Qwen3-VL-2B-Instruct"


@pytest.fixture(scope="module")
def temp_extra_llm_api_options_file(request):
    temp_dir = tempfile.gettempdir()
    temp_file_path = os.path.join(temp_dir, "extra_llm_api_options.yaml")
    try:
        extra_llm_api_options_dict = {
            "kv_cache_config": {
                "enable_block_reuse": False,
                "free_gpu_memory_fraction": 0.6,
                "use_kv_cache_manager_v2": True,
            },
            "max_num_tokens": 16384,  # for pytorch backend
            # NOTE: This is for video support.
            "build_config": {
                "max_num_tokens": 16384,
            },
        }

        with open(temp_file_path, 'w') as f:
            yaml.dump(extra_llm_api_options_dict, f)

        yield temp_file_path
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)


@pytest.fixture(scope="module")
def server(model_name: str, temp_extra_llm_api_options_file: str):
    model_path = get_model_path(model_name)
    args = ["--extra_llm_api_options", temp_extra_llm_api_options_file]
    # The example client sends local paths under the test data root.
    env = os.environ.copy()
    env["TRTLLM_MEDIA_ALLOWED_INPUT_DIR"] = str(llm_models_root() /
                                                "multimodals" / "test_data")
    with RemoteOpenAIServer(model_path, port=8000, cli_args=args,
                            env=env) as remote_server:
        yield remote_server


@pytest.fixture(scope="module")
def example_root():
    llm_root = os.getenv("LLM_ROOT")
    return os.path.join(llm_root, "examples", "serve")


@pytest.mark.parametrize(
    "exe, script",
    [("python3", "openai_chat_client_for_multimodal.py"),
     pytest.param(
         "bash",
         "aiperf_client_for_multimodal.sh",
         marks=pytest.mark.skipif(
             sys.version_info >= (3, 14),
             reason="AIPerf does not support Python 3.14 or later",
         ),
     )])
def test_trtllm_serve_examples(exe: str, script: str, model_name: str,
                               server: RemoteOpenAIServer, example_root: str):
    client_script = os.path.join(example_root, script)
    custom_env = os.environ.copy()
    if script.startswith("aiperf"):
        custom_env["AIPERF_TOKENIZER_PATH"] = get_model_path(model_name)
    run_command_with_output([exe, client_script], env=custom_env, timeout=600)
