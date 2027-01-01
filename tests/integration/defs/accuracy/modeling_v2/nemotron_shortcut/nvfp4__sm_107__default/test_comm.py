# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Allocate the Rubin devices before the unit test starts its MPI ranks."""

from pathlib import Path

import pytest

from .....conftest import skip_no_rubin
from .....runner_interface import PythonRunnerInterface
from .....test_unittests import test_unittests_v2 as _run_unit_test


@skip_no_rubin
@pytest.mark.skip_less_device(4)
def test_rubin_dep4_wide_fp8(
    llm_root: str,
    llm_venv: PythonRunnerInterface,
    output_dir: str | None,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    case = (
        "unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/comm/"
        "test_dep_lamport.py::test_rubin_dep4_wide_fp8"
    )
    _run_unit_test(llm_root, llm_venv, case, output_dir or str(tmp_path), request)
