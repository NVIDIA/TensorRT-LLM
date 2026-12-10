# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's multi-rank launchers (`_v41_launch`): the ranks get the checkout on PYTHONPATH only when it is the
tensorrt_llm this process imports (CI runs an unbuilt checkout beside an installed wheel; the checkout first on the
path broke every rank's import), and every launcher's deadline plus the grace stays below the CI timeouts around it."""

import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

__extra_import_path__ = ["."]
import _v41_launch  # noqa: E402

pytestmark = pytest.mark.cpu_only

_HERE = Path(__file__).resolve().parent
_INNER_PYTEST_TIMEOUT_S = 2400  # tests/integration/defs/test_unittests.py


def _origin(path):
    return lambda name: NS(origin=str(path))


def test_an_installed_wheel_keeps_the_checkout_off_the_path(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    monkeypatch.setattr(
        _v41_launch.importlib.util,
        "find_spec",
        _origin(tmp_path / "site" / "tensorrt_llm" / "__init__.py"),
    )
    assert _v41_launch.rank_env("0,1")["PYTHONPATH"] == "/somewhere"


@pytest.mark.parametrize(
    "launcher, entry",
    [
        (
            "flash_nvfp4__sm_103__dep/ops/moe/_cute_dsl_megamoe_nvfp4_op_matrix.py",
            "flash_nvfp4__sm_103__dep/ops/moe/test_modeling_v2_cute_dsl_megamoe_nvfp4.py",
        ),
        ("ops/moe/_moe_a2a_op_matrix.py", "ops/moe/test_modeling_v2_moe_a2a.py"),
        ("ops/moe/_moe_a2a_vs_stock.py", "ops/moe/test_modeling_v2_moe_a2a_vs_stock.py"),
        (
            "_megamoe_target_layer_matrix.py",
            "flash_nvfp4__sm_103__dep/test_modeling_v2_dep_megamoe_target_layer.py",
        ),
        ("_megamoe_placement_invariance.py", None),
    ],
)
def test_deadlines_end_before_the_ci_timeouts(launcher, entry):
    deadline = _v41_launch.launcher_deadline(_HERE / launcher) + _v41_launch.GRACE_S
    assert deadline < _INNER_PYTEST_TIMEOUT_S
    if entry is None:
        return
    # the test-db entries that run it (TIMEOUT in minutes; anchor to the YAML item so --ignore=...
    # flags do not match)
    lists = (_v41_launch.REPO_ROOT / "tests/integration/test_lists/test-db").glob("*.yml")
    pattern = (
        r"(?m)^\s*-\s+unittest/_torch/modeling_v2/models/deepseek_v41/"
        rf"{re.escape(entry)} TIMEOUT \((\d+)\)"
    )
    minutes = [int(m) for p in lists for m in re.findall(pattern, p.read_text())]
    assert minutes and all(deadline < m * 60 for m in minutes), (launcher, minutes)


@pytest.mark.parametrize(
    "launcher",
    [
        "flash_nvfp4__sm_103__dep/ops/moe/_cute_dsl_megamoe_nvfp4_op_matrix.py",
        "ops/moe/_moe_a2a_op_matrix.py",
        "ops/moe/_moe_a2a_vs_stock.py",
        "_megamoe_target_layer_matrix.py",
        "_megamoe_placement_invariance.py",
    ],
)
def test_mpirun_launchers_allow_root_containers(launcher):
    """CI containers run as root; every standalone mpirun launcher must pass --allow-run-as-root."""
    src = (_HERE / launcher).read_text()
    assert "--allow-run-as-root" in src, f"{launcher} omits --allow-run-as-root for PRRTE"


def test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers():
    """`_fp4_moe_test_utils` imports `_precision` / `_validating` from `tests/unittest/_torch/modeling_v2`."""
    launcher = _HERE / "ops/moe/_moe_a2a_op_matrix.py"
    mv2_tests = launcher.resolve().parents[4]
    assert (mv2_tests / "_precision.py").is_file()
    assert (mv2_tests / "moe" / "_fp4_moe_test_utils.py").is_file()
    src = launcher.read_text()
    assert "mv2_tests" in src and 'mv2_tests / "moe"' in src
