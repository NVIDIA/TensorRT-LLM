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
            "ops/moe/_cute_dsl_megamoe_nvfp4_op_matrix.py",
            "ops/moe/test_modeling_v2_cute_dsl_megamoe_nvfp4.py",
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
    "launcher, devices, extra_env",
    [
        ("ops/moe/_cute_dsl_megamoe_nvfp4_op_matrix.py", "0,1,2,3", {}),
        ("ops/moe/_moe_a2a_op_matrix.py", "0,1", {}),
        ("ops/moe/_moe_a2a_vs_stock.py", "0,1", {}),
        ("_megamoe_target_layer_matrix.py", "0,1,2,3", {"TARGET": "dep"}),
        ("_megamoe_placement_invariance.py", "0,1,2,3", {"TARGET": "dep"}),
    ],
)
def test_mpirun_launchers_allow_root_containers(monkeypatch, launcher, devices, extra_env):
    """CI containers run as root; every standalone mpirun launcher must pass --allow-run-as-root before Python."""
    import importlib.util
    import subprocess
    import sys

    import torch

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", devices)
    for key, value in extra_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    seen = []

    class _Done:
        pid = 1

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, *args, **kwargs):
        seen.append(list(cmd))
        return _Done()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    path = _HERE / launcher
    spec = importlib.util.spec_from_file_location(f"_launch_check_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    mod._spawn_ranks()
    assert len(seen) == 1, seen
    cmd = seen[0]
    assert cmd[0] == "mpirun", cmd
    assert "--allow-run-as-root" in cmd, f"{launcher} omits --allow-run-as-root: {cmd}"
    assert cmd.index("--allow-run-as-root") < cmd.index(sys.executable), cmd


def test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers():
    """`_add_moe_test_helper_paths` makes `_precision` and `_validating` importable in an isolated worker process."""
    import subprocess
    import sys

    launcher = _HERE / "ops/moe/_moe_a2a_op_matrix.py"
    code = (
        "import importlib.util, sys, types; "
        "t = types.ModuleType('torch'); t.Generator = t.Tensor = object; sys.modules['torch'] = t; "
        f"spec = importlib.util.spec_from_file_location('_m', {str(launcher)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "mod._add_moe_test_helper_paths(); "
        "assert importlib.util.find_spec('_precision') is not None; "
        "assert importlib.util.find_spec('_validating') is not None; "
        "assert importlib.util.find_spec('_fp4_moe_test_utils') is not None"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
