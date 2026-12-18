# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""trtllm-atrium runs the vendored Atrium's service / hostd / profiles without importing tensorrt_llm."""

import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import tensorrt_llm

pytestmark = pytest.mark.cpu_only

EXPERIMENTAL = (
    Path(tensorrt_llm.__file__).parent / "_torch" / "pyexecutor" / "kv_cache" / "experimental"
)
# setup.py installs the launcher as a script (bin/), not into the package; else the source tree's copy
_REPO = next(
    p for p in Path(__file__).resolve().parents if (p / "tensorrt_llm" / "_torch").is_dir()
)
LAUNCHER = shutil.which("trtllm-atrium") or str(
    _REPO / "tensorrt_llm" / "_torch" / "pyexecutor" / "kv_cache" / "experimental" / "trtllm-atrium"
)


def _run(*args, env=None):
    return subprocess.run(
        [sys.executable, str(LAUNCHER), *args],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, **(env or {})},
    )


def test_service_and_hostd_start_from_the_vendored_tree_without_tensorrt_llm():
    for cmd in ("service", "hostd", "profiles"):
        r = _run(cmd, "--help")
        assert r.returncode == 0, r.stderr[-2000:]
        assert "usage" in r.stdout.lower()
    # the same launch in-process, reporting at exit which atrium ran and whether tensorrt_llm got imported
    for cmd in ("service", "profiles"):
        probe = (
            "import atexit, runpy, sys\n"
            "atexit.register(lambda: print('PROBE', sys.modules['atrium'].__file__, 'tensorrt_llm' in sys.modules))\n"
            f"sys.argv = [{str(LAUNCHER)!r}, {cmd!r}, '--help']\n"
            f"runpy.run_path({str(LAUNCHER)!r}, run_name='__main__')\n"
        )
        r = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, timeout=300
        )
        assert r.returncode == 0, r.stderr[-2000:]
        _, atrium_file, trtllm_loaded = r.stdout.strip().splitlines()[-1].split()
        assert atrium_file.startswith(str(EXPERIMENTAL / "atrium"))
        assert trtllm_loaded == "False"


def test_prebuild_builds_into_the_native_dir(tmp_path):
    if shutil.which(os.environ.get("CC", "cc")) is None:
        pytest.skip("no C compiler")
    r = _run("prebuild", env={"TRTLLM_ATRIUM_NATIVE_DIR": str(tmp_path)})
    assert r.returncode == 0, r.stderr[-2000:]
    assert "FAILED" not in r.stdout, r.stdout
    assert list(tmp_path.glob("pacer_*.so")) and list(tmp_path.glob("epoch_*.so")), r.stdout


@pytest.mark.parametrize("ret, rc", [(None, 0), (0, 0), (3, 3)])
def test_the_launcher_exits_with_the_service_or_hostd_status(monkeypatch, ret, rc):
    launcher = runpy.run_path(LAUNCHER, run_name="trtllm_atrium")["main"]
    calls = []

    def import_module(name):
        return SimpleNamespace(main=lambda argv: calls.append((name, argv)) or ret)

    monkeypatch.setitem(
        launcher.__globals__,
        "importlib",
        SimpleNamespace(import_module=import_module, util=launcher.__globals__["importlib"].util),
    )
    monkeypatch.setattr(sys, "path", list(sys.path))
    for cmd, module in (
        ("service", "atrium.service.main"),
        ("hostd", "atrium.hostd.daemon"),
        ("profiles", "atrium.profiles.__main__"),
    ):
        monkeypatch.setattr(sys, "argv", ["trtllm-atrium", cmd, "--flag"])
        assert launcher() == rc
        assert calls.pop() == (module, ["--flag"])


def test_profiles_read_the_packages_deployments_without_atrium_deployments():
    env = {k: v for k, v in os.environ.items() if k != "ATRIUM_DEPLOYMENTS"}

    def run(*args):
        return subprocess.run(
            [sys.executable, str(LAUNCHER), "profiles", *args],
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
        )

    r = run("validate")
    assert r.returncode == 0 and "0 keys" in r.stdout and "0 errors" in r.stdout, (
        r.stdout + r.stderr
    )
    r = run("env", "system=gb300-nvl72", "--role", "gen")
    assert r.returncode == 0, r.stderr[-2000:]
    assert 'export TRTLLM_ATRIUM_HOST_UNIFIED="${TRTLLM_ATRIUM_HOST_UNIFIED:-1}"' in r.stdout
    # the package ships no workload facet and no key: a key names the folder it read and the variable
    r = run("env", "trtllm/muse-spark-nvfp4/gb300-nvl72/dep4/dep16/w", "--role", "ctx")
    assert r.returncode == 1 and "no facet deployments/facets/workload/w.toml" in r.stderr
    assert str(EXPERIMENTAL / "deployments") in r.stderr and "ATRIUM_DEPLOYMENTS" in r.stderr


def test_unknown_command_prints_usage():
    r = _run("bogus")
    assert r.returncode == 2 and "usage" in r.stderr
