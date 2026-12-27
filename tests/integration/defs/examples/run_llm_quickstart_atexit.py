# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import argparse
import atexit
import os
from pathlib import Path

from tensorrt_llm import LLM, SamplingParams

ATEXIT_SHUTDOWN_MARKER = "ATEXIT_SHUTDOWN_VERIFIED"


def _run_generation(llm: LLM, prompts: list[str],
                    sampling_params: SamplingParams) -> None:
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--atexit",
        action="store_true",
        help="Keep LLM live until interpreter exit to exercise atexit shutdown.",
    )
    args = parser.parse_args()

    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

    model_path = Path(os.environ.get("LLM_MODELS_ROOT")) / "Qwen3/Qwen3-0.6B"
    print(f'model_path: {model_path}')

    if args.atexit:
        # Register before LLM(...) so LIFO atexit order runs this check AFTER
        # LLM._shutdown_wrapper shuts down the live executor at interpreter exit.
        llm_ref = []

        def _verify_atexit_shutdown() -> None:
            assert llm_ref, "LLM instance was never constructed"
            instance = llm_ref[0]
            assert not instance.executor_available, (
                "LLM executor is still live after atexit; "
                "atexit shutdown hook did not shut down the executor")
            print(ATEXIT_SHUTDOWN_MARKER, flush=True)

        atexit.register(_verify_atexit_shutdown)

        llm = LLM(model=str(model_path))
        llm_ref.append(llm)
        _run_generation(llm, prompts, sampling_params)
        assert llm.executor_available, (
            "LLM executor was already shut down before interpreter exit")
    else:
        with LLM(model=str(model_path)) as llm:
            _run_generation(llm, prompts, sampling_params)
        assert not llm.executor_available, (
            "LLM executor was not shut down by context manager __exit__")
