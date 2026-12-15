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
"""First-100 GSM8K regression for the aggregated NVFP4 serving recipe.

QA/LR selects the first 100 questions on four GB300s with a 45-minute timeout
and a minimum score of 95/100. Stage the checkpoints under
LLM_MODELS_ROOT/beam/nvfp4-dflash2-fp8kv or configure the relative input paths
documented in the evaluator README. The recipe supplies the default FP8 scales.
A selected run requires the staged inputs unless explicitly disabled.
Results and resumable records go below <--output-dir>/nvfp4_serving_gsm8k_first100.
"""

import os

import pytest

from .....conftest import get_device_count, get_llm_root, llm_models_root
from ....accuracy_core import assert_acceptance_length
from ....gsm8k_first100 import deployment, runner
from ....gsm8k_first100.public import records


@pytest.mark.skip_less_device(4)
@pytest.mark.skip_device_not_contain(["GB300"])
def test_gsm8k_first100(request, timeout_from_marker, timeout_from_command_line):
    if int(get_device_count()) != 4:
        pytest.skip("first-100 qualification requires exactly four visible GB300 GPUs")
    environ = dict(os.environ)
    environ.setdefault(deployment.GUARD_ENV, "1")
    environ[deployment.MODE_ENV] = "regression"
    summary = runner.run_first100(
        environ=environ,
        models_root=llm_models_root,
        repo_root=get_llm_root,
        timeout_s=(
            timeout_from_marker if timeout_from_marker is not None else timeout_from_command_line
        ),
        output_dir=request.config.getoption("--output-dir"),
    )
    problems = list(summary["verdict"]["problems"])
    try:
        acceptance_length = records.measured_acceptance_length(summary)
        print(f"Beam DFlash2 mean acceptance length: {acceptance_length:.6f}")
        assert_acceptance_length("BeamNVFP4TP4::dflash2_fp8kv_gsm8k_first100", acceptance_length)
    except (ValueError, AssertionError) as error:
        problems.append(str(error))
    if problems:
        pytest.fail("; ".join(problems) + f" (results: {summary['results_dir']})", pytrace=False)
