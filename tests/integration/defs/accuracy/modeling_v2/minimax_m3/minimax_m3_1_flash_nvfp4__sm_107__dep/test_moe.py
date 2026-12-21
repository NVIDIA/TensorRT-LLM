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
"""MiniMax M3.1 DEP SM107 expert-parallel numerical checks on synthetic weights."""

from pathlib import Path

import pytest

from .....conftest import skip_no_rubin
from .....runner_interface import PythonRunnerInterface
from .....test_unittests import test_unittests_v2 as _run_unit_test


@skip_no_rubin
@pytest.mark.skip_less_device(4)
def test_m31_moe_across_ranks(
    llm_root: str,
    llm_venv: PythonRunnerInterface,
    output_dir: str | None,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    """QA allocates from these outer marks before the unit test launches its MPI pool."""
    case = (
        "unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/"
        "test_modeling_v2_m31_dep_megamoe.py::test_m31_moe_across_ranks"
    )
    _run_unit_test(llm_root, llm_venv, case, output_dir or str(tmp_path), request)
