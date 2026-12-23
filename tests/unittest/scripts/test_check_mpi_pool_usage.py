#!/usr/bin/env python3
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
"""Unit tests for scripts/check_mpi_pool_usage.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_mpi_pool_usage.py"


@pytest.fixture(scope="module")
def mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_mpi_pool_usage", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "source, expected_lines",
    [
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor\nexecutor = MPIPoolExecutor(2)\n",
            [2],
            id="direct_call",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor as Pool\nexecutor = Pool(2)\n",
            [2],
            id="aliased_futures_import",
        ),
        pytest.param(
            "from mpi4py.futures.pool import MPIPoolExecutor as Pool\nexecutor = Pool(2)\n",
            [2],
            id="aliased_pool_import",
        ),
        pytest.param(
            "import mpi4py.futures as futures\nexecutor = futures.MPIPoolExecutor(2)\n",
            [2],
            id="attribute_call",
        ),
        pytest.param(
            "import mpi4py.futures\nexecutor = mpi4py.futures.MPIPoolExecutor(2)\n",
            [2],
            id="qualified_module_call",
        ),
        pytest.param(
            "from mpi4py import futures\nexecutor = futures.pool.MPIPoolExecutor(2)\n",
            [2],
            id="from_mpi4py_futures_pool_call",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor as Pool\n"
            "def run_mp() -> None:\n"
            "    from multiprocessing import Pool\n"
            "    Pool(2)\n"
            "def run_mpi() -> None:\n"
            "    Pool(2)\n",
            [6],
            id="local_shadow_does_not_suppress_outer_mpi_alias",
        ),
        pytest.param(
            "try:\n"
            "    from mpi4py.futures import MPIPoolExecutor as Pool\n"
            "except ImportError:\n"
            "    from multiprocessing import Pool\n"
            "Pool(2)\n",
            [5],
            id="try_except_fallback_keeps_mpi_binding",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor as Pool\n"
            "class TestPools:\n"
            "    from multiprocessing import Pool\n"
            "    def test_pool(self) -> None:\n"
            "        Pool(2)\n",
            [5],
            id="class_namespace_does_not_shadow_method_globals",
        ),
        pytest.param(
            "def make_pool():\n"
            "    return Pool(2)\n"
            "from mpi4py.futures import MPIPoolExecutor as Pool\n"
            "make_pool()\n",
            [2],
            id="late_module_import_resolved_in_function",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor as Pool\n"
            "class TestPools:\n"
            "    before = Pool(2)\n"
            "    if flag:\n"
            "        from multiprocessing import Pool\n"
            "    maybe_mpi = Pool(2)\n"
            "    from multiprocessing import Pool\n"
            "    after = Pool(2)\n",
            [3, 6],
            id="class_body_eager_order_and_branch_merge",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor as Pool\n"
            "class TestPools:\n"
            "    from multiprocessing import Pool\n"
            "    leftmost_ok = [x for x in Pool(2)]\n"
            "    body_mpi = [Pool(2) for _ in range(1)]\n",
            [5],
            id="comprehension_body_outside_class_scope",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor as Pool\n"
            "def outer():\n"
            "    from multiprocessing import Pool\n"
            "    def inner():\n"
            "        global Pool\n"
            "        return Pool(2)\n"
            "    return inner()\n",
            [6],
            id="global_declaration_bypasses_enclosing_shadow",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor\n"
            "def make_pool():\n"
            "    Pool = MPIPoolExecutor\n"
            "    return Pool(2)\n",
            [4],
            id="local_assignment_to_mpi_constructor_rejected",
        ),
    ],
)
def test_check_file_rejects_direct_mpi_pool_executor_calls(
    mod: ModuleType,
    tmp_path: Path,
    source: str,
    expected_lines: list[int],
) -> None:
    target = tmp_path / "test_sample.py"
    target.write_text(source, encoding="utf-8")

    violations = mod._check_file(target)

    assert [lineno for lineno, _ in violations] == expected_lines


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor\n"
            "from tensorrt_llm.executor.mpi_session import create_mpi_pool_executor\n"
            "def make_pool() -> MPIPoolExecutor:\n"
            "    return create_mpi_pool_executor(2)\n",
            id="annotation_and_factory",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor as Pool\n"
            "def run_mp() -> None:\n"
            "    from multiprocessing import Pool\n"
            "    with Pool(2):\n"
            "        pass\n",
            id="local_multiprocessing_pool_shadows_alias",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor as Pool\n"
            "class LocalClassBody:\n"
            "    from multiprocessing import Pool\n"
            "    pool = Pool(2)\n",
            id="class_body_expression_sees_class_local_shadow",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor as Pool\n"
            "from multiprocessing import Pool as LocalPool\n"
            "def make_pool(cm, items) -> None:\n"
            "    Pool = LocalPool\n"
            "    Pool(2)\n"
            "def loop_ctx_except(cm, items) -> None:\n"
            "    for Pool in items:\n"
            "        Pool(2)\n"
            "    with cm as Pool:\n"
            "        Pool(2)\n"
            "    try:\n"
            "        pass\n"
            "    except Exception as Pool:\n"
            "        Pool(2)\n",
            id="non_import_local_bindings_shadow_alias",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor as Pool\n"
            "from multiprocessing import Pool as LocalPool\n"
            "pools = [Pool(2) for Pool in [LocalPool]]\n",
            id="comprehension_target_shadows_mpi_alias",
        ),
        pytest.param(
            "class FakeModule:\n"
            "    @staticmethod\n"
            "    def MPIPoolExecutor(n: int) -> int:\n"
            "        return n\n"
            "FakeModule.MPIPoolExecutor(2)\n",
            id="non_mpi4py_attribute_allowed",
        ),
        pytest.param(
            'DOC = "MPIPoolExecutor(2)"\n# MPIPoolExecutor(2)\n',
            id="string_and_comment_only",
        ),
        pytest.param(
            "from mpi4py.futures import MPIPoolExecutor\ndef broken(:\n    MPIPoolExecutor(2)\n",
            id="syntax_error_skipped",
        ),
    ],
)
def test_check_file_allows_non_calls_and_skips_syntax_errors(
    mod: ModuleType,
    tmp_path: Path,
    source: str,
) -> None:
    target = tmp_path / "test_sample.py"
    target.write_text(source, encoding="utf-8")

    assert mod._check_file(target) == []


def test_main_exit_codes(
    mod: ModuleType,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    clean = tmp_path / "test_clean.py"
    clean.write_text("x = 1\n", encoding="utf-8")
    bad = tmp_path / "test_bad.py"
    bad.write_text("from mpi4py.futures import MPIPoolExecutor\nMPIPoolExecutor(2)\n", "utf-8")

    assert mod.main(["check_mpi_pool_usage.py"]) == 0
    assert mod.main(["check_mpi_pool_usage.py", str(clean)]) == 0
    assert mod.main(["check_mpi_pool_usage.py", str(clean), str(bad)]) == 1
    assert f"{bad}:2:" in capfd.readouterr().out
