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
"""Tests for the AgentX client's check that the installed aiperf is the agentx fork."""

import importlib.util
import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

# No GPU dependency. The l0_cpu stage runs pytest with ``-m cpu_only`` and conftest
# drops any file lacking this marker.
pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
AGENTX_CLIENT_PATH = REPO_ROOT / "tests" / "integration" / "defs" / "perf" / "agentx_client.py"

# Every module aiperf_is_usable imports besides the fork-only scenario registry.
_STUB_MODULES = ("cyclopts", "datasets", "transformers", "pydantic", "msgspec", "orjson")


@pytest.fixture
def client() -> ModuleType:
    spec = importlib.util.spec_from_file_location("perf_agentx_client", AGENTX_CLIENT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_stub_site(
    root: Path,
    *,
    fork: bool,
    datasets_version: str = "4.7.0",
    url: str = "https://github.com/SemiAnalysisAI/agentx-harness.git",
) -> None:
    """Stand-in packages: PyPI aiperf 0.13+, or the fork installed from its repository.

    Both ship the AgentX scenario registry (PyPI aiperf does since 0.13.0); only
    the fork has the PEP 610 record of an install from the agentx-harness repo.
    """
    for name in _STUB_MODULES:
        version = datasets_version if name == "datasets" else "1.0.0"
        (root / name).mkdir()
        (root / name / "__init__.py").write_text(f"__version__ = {version!r}\n")
    registry = root / "aiperf" / "common" / "scenario"
    registry.mkdir(parents=True)
    for package in (root / "aiperf", root / "aiperf" / "common", registry):
        (package / "__init__.py").write_text("")
    (registry / "registry.py").write_text(
        "SCENARIOS = {'inferencex-agentx-mvp': object()}\n"
        "def get_scenario(name):\n"
        "    return SCENARIOS[name]\n"
    )
    dist_info = root / "aiperf-0.13.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: aiperf\nVersion: 0.13.0\n")
    if fork:
        record = {"url": url, "vcs_info": {"vcs": "git", "commit_id": "754356e"}}
        (dist_info / "direct_url.json").write_text(json.dumps(record))


def _probe(client: ModuleType, monkeypatch, site: Path, ref: str = "") -> tuple[bool, str]:
    """Run aiperf_is_usable with only the stub packages importable; return (usable, log)."""
    real_run = subprocess.run

    def run(argv, **kwargs):
        # -I keeps the host interpreter's own site-packages out of the probe.
        probe = argv[-1]
        return real_run(
            [sys.executable, "-I", "-c", f"import sys\nsys.path.insert(0, {str(site)!r})\n{probe}"],
            **kwargs,
        )

    logged = []
    if ref:
        monkeypatch.setenv("AGENTX_AIPERF_REF", ref)
    else:
        monkeypatch.delenv("AGENTX_AIPERF_REF", raising=False)
    monkeypatch.setattr(client.subprocess, "run", run)
    monkeypatch.setattr(client, "_log", logged.append)
    return client.aiperf_is_usable(), "\n".join(logged)


def test_upstream_aiperf_is_not_usable(client: ModuleType, monkeypatch, tmp_path: Path):
    # requirements-dev.txt installs the PyPI aiperf. Since 0.13.0 it ships the
    # AgentX scenario too, but not the fork's CLI (--warmup-requests-per-lane);
    # it must trigger the fork install, not skip it.
    _write_stub_site(tmp_path, fork=False)
    usable, log = _probe(client, monkeypatch, tmp_path)
    assert not usable
    assert "not installed from https://github.com/SemiAnalysisAI/agentx-harness.git" in log


def test_agentx_fork_is_usable(client: ModuleType, monkeypatch, tmp_path: Path):
    _write_stub_site(tmp_path, fork=True)
    usable, log = _probe(client, monkeypatch, tmp_path)
    assert usable
    assert log == ""


@pytest.mark.parametrize(
    "ref, recorded, usable",
    [
        # pip records the URL without credentials (and without the revision).
        (
            "git+https://user:token@git.example.com/org/agentx-harness.git@754356e",
            "https://git.example.com/org/agentx-harness.git",
            True,
        ),
        (
            "git+https://user:token@git.example.com/org/agentx-harness.git",
            "https://git.example.com/org/agentx-harness.git",
            True,
        ),
        # A revision may contain slashes.
        (
            "git+https://github.com/SemiAnalysisAI/agentx-harness.git@refs/pull/123/head",
            "https://github.com/SemiAnalysisAI/agentx-harness.git",
            True,
        ),
        # Quotes and braces in the ref must not reach the probe's source.
        (
            "git+file:///data/o'neil/{x}/agentx-harness@754356e",
            "file:///data/o'neil/{x}/agentx-harness",
            True,
        ),
        # Another repository is rejected, and the diagnostic carries no credentials.
        (
            "git+https://user:token@git.example.com/org/agentx-harness.git@754356e",
            "https://git:secret@other.example.com/org/agentx-harness.git",
            False,
        ),
    ],
)
def test_fork_from_an_overridden_ref(
    client: ModuleType, monkeypatch, tmp_path: Path, ref: str, recorded: str, usable: bool
):
    _write_stub_site(tmp_path, fork=True, url=recorded)
    result, log = _probe(client, monkeypatch, tmp_path, ref)
    assert result is usable, log
    if not usable:
        assert "not installed from https://git.example.com/org/agentx-harness.git" in log
        assert "installed from: https://other.example.com/org/agentx-harness.git" in log
    assert "token" not in log and "secret" not in log


def test_fork_without_the_scenario_is_reported(client: ModuleType, monkeypatch, tmp_path: Path):
    _write_stub_site(tmp_path, fork=True)
    registry = tmp_path / "aiperf" / "common" / "scenario" / "registry.py"
    registry.write_text("def get_scenario(name):\n    raise KeyError(name)\n")
    usable, log = _probe(client, monkeypatch, tmp_path)
    assert not usable
    assert client.AGENTX_SCENARIO in log


def test_fork_with_old_datasets_is_not_usable(client: ModuleType, monkeypatch, tmp_path: Path):
    _write_stub_site(tmp_path, fork=True, datasets_version="3.1.0")
    usable, log = _probe(client, monkeypatch, tmp_path)
    assert not usable
    assert "datasets 3.1.0" in log


@pytest.mark.parametrize("recovered_after_install", [True, False])
def test_probe_timeout_attempts_one_recovery(
    client: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    recovered_after_install: bool,
) -> None:
    """A timed-out probe allows one install and still rejects an unusable stack."""
    timeout = subprocess.TimeoutExpired([sys.executable, "-c", "probe"], timeout=120)
    fork_url = "https://github.com/SemiAnalysisAI/agentx-harness.git\n"
    after_install = (
        subprocess.CompletedProcess([], 0, stdout=fork_url) if recovered_after_install else timeout
    )
    run = Mock(side_effect=[timeout, after_install])
    install = Mock()
    heartbeat = Mock(return_value=nullcontext())
    monkeypatch.delenv("AGENTX_FORCE_REINSTALL", raising=False)
    monkeypatch.delenv("AGENTX_AIPERF_REF", raising=False)
    monkeypatch.setattr(client.subprocess, "run", run)
    monkeypatch.setattr(client, "_pip", install)
    monkeypatch.setattr(client, "_Heartbeat", heartbeat)

    if recovered_after_install:
        client.ensure_aiperf("http://h:1", "test-model")
    else:
        with pytest.raises(RuntimeError, match="still not importable after install"):
            client.ensure_aiperf("http://h:1", "test-model")

    assert run.call_count == 2
    assert all(call.kwargs["timeout"] == 120 for call in run.call_args_list)
    heartbeat.assert_called_once_with("http://h:1", "test-model")
    aiperf_installs = [
        call
        for call in install.call_args_list
        if f"aiperf @ {client.DEFAULT_AIPERF_REF}" in call.args
    ]
    assert len(aiperf_installs) == 1
    expected_timeouts = 1 if recovered_after_install else 2
    assert capfd.readouterr().out.count("import probe timed out after 120s") == expected_timeouts


def _default_cmd(client: ModuleType, monkeypatch) -> list[str]:
    monkeypatch.delenv("AGENTX_EXTRA_ARGS", raising=False)
    args = client.parse_args(
        ["--model", "/m", "--concurrency", "8", "--dataset", "d", "--host", "h", "--port", "1"]
    )
    return client.build_aiperf_cmd(args, "http://h:1", "/tmp/a")


def test_command_runs_the_scenario_the_probe_checks(client: ModuleType, monkeypatch):
    cmd = _default_cmd(client, monkeypatch)
    assert cmd[cmd.index("--scenario") + 1] == client.AGENTX_SCENARIO


def test_command_keeps_special_tokens_in_the_text(client: ModuleType, monkeypatch):
    # Under the scenario's forced ignore_eos, a one-token response can be the
    # end-of-sequence token; without this it decodes to no text at all.
    cmd = _default_cmd(client, monkeypatch)
    extra_inputs = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--extra-inputs"]
    assert "skip_special_tokens:false" in extra_inputs


def test_command_runs_aiperf_from_the_checked_interpreter(client: ModuleType, monkeypatch):
    # The probe and the install use sys.executable; a bare "aiperf" on PATH could be
    # another installation, e.g. the upstream build without the AgentX scenario.
    cmd = _default_cmd(client, monkeypatch)
    assert cmd[:4] == [sys.executable, "-m", "aiperf", "profile"]
