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
"""CPU-only tests for Ray OpenTelemetry environment defaults in test conftests."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[3]

_SPY_RAY_SOURCE = """\
import os
from types import SimpleNamespace

OBSERVED_ON_IMPORT = os.environ.get("RAY_enable_open_telemetry")
INIT_OBSERVED = []
_initialized = False


class _RayError(Exception):
    pass


exceptions = SimpleNamespace(RayError=_RayError)


def init(*args, **kwargs):
    global _initialized
    INIT_OBSERVED.append(os.environ.get("RAY_enable_open_telemetry"))
    _initialized = True


def is_initialized():
    return _initialized


def shutdown():
    global _initialized
    _initialized = False


def get_runtime_context():
    return SimpleNamespace(gcs_address="127.0.0.1:6379")
"""

_CHECK_SCRIPT = """\
import ast
import copy
import importlib.util
import os
import signal
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

repo_root = Path(sys.argv[1])
spy_dir = Path(sys.argv[2])
preset = None if sys.argv[3] == "__UNSET__" else sys.argv[3]
expected = sys.argv[4]

# Put spy ray first so `import ray` records the env var value at import time.
sys.path.insert(0, str(spy_dir))


def _reset_env():
    if preset is None:
        os.environ.pop("RAY_enable_open_telemetry", None)
    else:
        os.environ["RAY_enable_open_telemetry"] = preset


def _fake_config(run_ray=False):
    def _getoption(name, *args, **kwargs):
        if name == "--run-ray":
            return run_ray
        if args:
            return args[0]
        return kwargs.get("default", None)

    return SimpleNamespace(
        addinivalue_line=lambda *a, **kw: None,
        getoption=_getoption,
        pluginmanager=SimpleNamespace(
            hasplugin=lambda *a: False,
            has_plugin=lambda *a: False,
            register=lambda *a: None,
        ),
    )


def _imports_ray(node):
    for child in ast.walk(node):
        if isinstance(child, ast.Import) and any(
            alias.name == "ray" or alias.name.startswith("ray.")
            for alias in child.names
        ):
            return True
        if isinstance(child, ast.ImportFrom) and (
            child.module == "ray" or (child.module or "").startswith("ray.")
        ):
            return True
    return False


def _compile_function(tree, path, func_name, namespace):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            fn_node = copy.copy(node)
            fn_node.decorator_list = []
            fn_node.returns = None
            mod = ast.Module(body=[fn_node], type_ignores=[])
            ast.fix_missing_locations(mod)
            exec(compile(mod, str(path), "exec"), namespace)
            return namespace[func_name]
    raise AssertionError(f"{func_name} not found in {path}")


# 1. tests/unittest/conftest.py sets the default before importing ray, in
# pytest_configure, in pytest_sessionstart, and in setup_ray_cluster.
unittest_path = repo_root / "tests/unittest/conftest.py"
unittest_tree = ast.parse(unittest_path.read_text(encoding="utf-8"), str(unittest_path))
ray_stmt_idx = next(
    (
        idx
        for idx, stmt in enumerate(unittest_tree.body)
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and _imports_ray(stmt)
    ),
    None,
)
assert ray_stmt_idx is not None, "Expected top-level ray import in tests/unittest/conftest.py"

sys.modules.pop("ray", None)
_reset_env()
prefix_mod = ast.Module(body=unittest_tree.body[: ray_stmt_idx + 1], type_ignores=[])
prefix_ns = {"__file__": str(unittest_path), "__name__": "unittest_conftest_prefix"}
exec(compile(prefix_mod, str(unittest_path), "exec"), prefix_ns)
spy_ray = sys.modules["ray"]
assert spy_ray.OBSERVED_ON_IMPORT == expected, (spy_ray.OBSERVED_ON_IMPORT, expected)
assert os.environ.get("RAY_enable_open_telemetry") == expected

_reset_env()
ut_configure = _compile_function(
    unittest_tree,
    unittest_path,
    "pytest_configure",
    {
        "os": os,
        "signal": signal,
        "dump_threads": lambda *a: None,
        "_prefetch_hooks": SimpleNamespace(pytest_configure=lambda *a: None),
        "tqdm": SimpleNamespace(tqdm=SimpleNamespace(monitor_interval=10)),
        "periodic_junit": SimpleNamespace(
            register_pytest_timeout_evidence=lambda *a: None
        ),
        "subtest_lastfailed": SimpleNamespace(register=lambda *a: None),
    },
)
ut_configure(_fake_config())
assert os.environ.get("RAY_enable_open_telemetry") == expected

_reset_env()
torch_stubs = ("torch", "torch._inductor", "torch._inductor.async_compile")
saved_torch = {name: sys.modules.get(name) for name in torch_stubs}
try:
    for mod_name in torch_stubs:
        mod = types.ModuleType(mod_name)
        mod.__path__ = []
        sys.modules[mod_name] = mod
    ut_sessionstart = _compile_function(
        unittest_tree,
        unittest_path,
        "pytest_sessionstart",
        {"os": os},
    )
    ut_sessionstart(SimpleNamespace(config=_fake_config(run_ray=True)))
    assert os.environ.get("RAY_enable_open_telemetry") == expected
finally:
    for mod_name, prev in saved_torch.items():
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev

_reset_env()
spy_ray.INIT_OBSERVED.clear()
real_sleep = time.sleep
time.sleep = lambda *_: None
try:
    ut_setup_ray = _compile_function(
        unittest_tree,
        unittest_path,
        "setup_ray_cluster",
        {"os": os, "ray": spy_ray},
    )
    setup_gen = ut_setup_ray()
    port = next(setup_gen)
    assert port == 6379
    assert spy_ray.INIT_OBSERVED == [expected], (spy_ray.INIT_OBSERVED, expected)
    try:
        next(setup_gen)
    except StopIteration:
        pass
finally:
    time.sleep = real_sleep

# 2. tests/unittest/_torch/ray_orchestrator/conftest.py sets the default at
# module import, in pytest_configure, and before importing ray in ray_cluster.
tllm_pkg = types.ModuleType("tensorrt_llm")
tllm_pkg.__path__ = []
tllm_utils = types.ModuleType("tensorrt_llm._utils")
tllm_utils.mpi_disabled = lambda: True
sys.modules["tensorrt_llm"] = tllm_pkg
sys.modules["tensorrt_llm._utils"] = tllm_utils
# Skip the optional torch/transformers FP8 kernel stub during this CPU env check.
sys.modules["torch"] = None
sys.modules["transformers"] = None

ray_orch_path = repo_root / "tests/unittest/_torch/ray_orchestrator/conftest.py"
sys.modules.pop("ray", None)
_reset_env()
spec = importlib.util.spec_from_file_location("ray_orch_conftest_under_test", ray_orch_path)
assert spec is not None and spec.loader is not None
ray_orch_conftest = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ray_orch_conftest
spec.loader.exec_module(ray_orch_conftest)
assert "ray" not in sys.modules
assert os.environ.get("RAY_enable_open_telemetry") == expected

for run_ray in (False, True):
    _reset_env()
    ray_orch_conftest.pytest_configure(_fake_config(run_ray=run_ray))
    assert os.environ.get("RAY_enable_open_telemetry") == expected

_reset_env()
sys.modules.pop("ray", None)
cluster_fn = getattr(ray_orch_conftest.ray_cluster, "__wrapped__", ray_orch_conftest.ray_cluster)
cluster_gen = cluster_fn()
port = next(cluster_gen)
assert port == 6379
spy_ray = sys.modules["ray"]
assert spy_ray.OBSERVED_ON_IMPORT == expected, (spy_ray.OBSERVED_ON_IMPORT, expected)
assert spy_ray.INIT_OBSERVED == [expected], (spy_ray.INIT_OBSERVED, expected)
try:
    next(cluster_gen)
except StopIteration:
    pass

# 3. tests/integration/defs/conftest.py does not import ray at load time and
# sets the default in pytest_configure.
integ_path = repo_root / "tests/integration/defs/conftest.py"
integ_tree = ast.parse(integ_path.read_text(encoding="utf-8"), str(integ_path))
top_level_ray_imports = [
    stmt
    for stmt in integ_tree.body
    if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    and _imports_ray(stmt)
]
assert not top_level_ray_imports, "tests/integration/defs/conftest.py must not import ray at load time"

integ_configure = _compile_function(
    integ_tree,
    integ_path,
    "pytest_configure",
    {
        "os": os,
        "_prefetch_hooks": SimpleNamespace(pytest_configure=lambda *a: None),
        "_split_by_model": SimpleNamespace(register_if_enabled=lambda *a: None),
        "tqdm": SimpleNamespace(tqdm=SimpleNamespace(monitor_interval=10)),
        "register_pytest_timeout_evidence": lambda *a: None,
        "_disagg_timeout": SimpleNamespace(register=lambda *a, **kw: None),
        "report_test_timeout": lambda *a, **kw: None,
    },
)
for run_ray in (False, True):
    _reset_env()
    integ_configure(_fake_config(run_ray=run_ray))
    assert os.environ.get("RAY_enable_open_telemetry") == expected
"""


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        pytest.param(None, "0", id="default-disables-otel"),
        pytest.param("1", "1", id="explicit-override-preserved"),
    ],
)
def test_conftests_configure_ray_open_telemetry_env(
    tmp_path: Path, preset: str | None, expected: str
) -> None:
    """Verify test conftests disable Ray OpenTelemetry by default before Ray imports."""
    spy_dir = tmp_path / "spy"
    spy_dir.mkdir()
    (spy_dir / "ray.py").write_text(_SPY_RAY_SOURCE, encoding="utf-8")

    env = os.environ.copy()
    if preset is None:
        env.pop("RAY_enable_open_telemetry", None)
    else:
        env["RAY_enable_open_telemetry"] = preset

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _CHECK_SCRIPT,
            str(_REPO_ROOT),
            str(spy_dir),
            "__UNSET__" if preset is None else preset,
            expected,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
