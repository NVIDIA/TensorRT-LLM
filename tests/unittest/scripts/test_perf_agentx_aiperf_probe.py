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
import shutil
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
    profile: str,
    direct_url: dict | None = None,
    datasets_version: str = "4.7.0",
) -> None:
    """Stand-in packages for stock PyPI releases (0.8/0.13/0.14) or the reference fork."""
    if root.exists():
        for child in root.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    for name in _STUB_MODULES:
        version = datasets_version if name == "datasets" else "1.0.0"
        (root / name).mkdir()
        (root / name / "__init__.py").write_text(f"__version__ = {version!r}\n")
    (root / "aiperf").mkdir()
    (root / "aiperf" / "__init__.py").write_text("")
    version_map = {"stock_08": "0.8.0", "stock_013": "0.13.0", "stock_014": "0.14.0"}
    aiperf_version = version_map.get(profile, "0.12.0")
    dist_info = root / f"aiperf-{aiperf_version}.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: aiperf\nVersion: {aiperf_version}\n"
    )
    if direct_url is not None:
        (dist_info / "direct_url.json").write_text(json.dumps(direct_url))
    if profile == "stock_08":
        return
    registry = root / "aiperf" / "common" / "scenario"
    registry.mkdir(parents=True)
    (root / "aiperf" / "common" / "__init__.py").write_text("")
    (registry / "__init__.py").write_text("")
    (registry / "registry.py").write_text(
        "SCENARIOS = {'inferencex-agentx-mvp': object()}\n"
        "def get_scenario(name):\n"
        "    return SCENARIOS[name]\n"
    )
    accepts_warmup = profile != "stock_013"
    (root / "aiperf" / "cli.py").write_text(
        "class _App:\n"
        "    def parse_args(self, tokens, **kwargs):\n"
        f"        if {not accepts_warmup!r} and '--warmup-requests-per-lane' in tokens:\n"
        "            raise ValueError('Unknown option: --warmup-requests-per-lane')\n"
        "        return None\n"
        "app = _App()\n"
    )
    if profile == "missing_weka":
        return
    loader = root / "aiperf" / "dataset" / "loader"
    loader.mkdir(parents=True)
    (root / "aiperf" / "dataset" / "__init__.py").write_text("")
    (loader / "__init__.py").write_text("")
    wsb_body = (
        "class ParentPrefixes:\n    pass\n"
        if profile == "stock_014"
        else "class TurnBlockGeometry:\n    pass\n"
    )
    (loader / "weka_synth_buf.py").write_text(wsb_body)


def _patch_probe_site(client: ModuleType, monkeypatch, site: Path) -> list[str]:
    """Route aiperf_is_usable's subprocess probe to an isolated stub site directory."""
    real_run = subprocess.run

    def run(argv, **kwargs):
        # -I keeps the host interpreter's own site-packages out of the probe.
        probe = argv[-1]
        return real_run(
            [sys.executable, "-I", "-c", f"import sys\nsys.path.insert(0, {str(site)!r})\n{probe}"],
            **kwargs,
        )

    logged: list[str] = []
    monkeypatch.setattr(client.subprocess, "run", run)
    monkeypatch.setattr(client, "_log", logged.append)
    return logged


def _probe(client: ModuleType, monkeypatch, site: Path) -> tuple[bool, str]:
    """Run aiperf_is_usable with only the stub packages importable; return (usable, log)."""
    logged = _patch_probe_site(client, monkeypatch, site)
    return client.aiperf_is_usable(), "\n".join(logged)


def _patch_ensure_env(client: ModuleType, monkeypatch, install: Mock, ref: str = "") -> Mock:
    """Configure ensure_aiperf() env/heartbeat/_pip hooks without mocking the probe."""
    heartbeat = Mock(return_value=nullcontext())
    monkeypatch.delenv("AGENTX_FORCE_REINSTALL", raising=False)
    if ref:
        monkeypatch.setenv("AGENTX_AIPERF_REF", ref)
    else:
        monkeypatch.delenv("AGENTX_AIPERF_REF", raising=False)
    monkeypatch.setattr(client, "_pip", install)
    monkeypatch.setattr(client, "_Heartbeat", heartbeat)
    return heartbeat


def test_upstream_aiperf_is_not_usable(client: ModuleType, monkeypatch, tmp_path: Path):
    # requirements-dev.txt installs the PyPI aiperf, which has no AgentX scenario
    # and rejects --scenario; it must trigger the fork install, not skip it.
    _write_stub_site(tmp_path, profile="stock_08")
    usable, log = _probe(client, monkeypatch, tmp_path)
    assert not usable
    assert "aiperf.common.scenario.registry" in log


@pytest.mark.parametrize(
    ("profile", "direct_url"),
    [
        ("stock_013", None),
        ("stock_014", None),
        ("stock_014", {"url": "file:///tmp/wheels/aiperf-0.14.0-py3-none-any.whl"}),
        (
            "stock_014",
            {
                "url": "https://github.com/SemiAnalysisAI/agentx-harness.git",
                "vcs_info": {
                    "vcs": "git",
                    "commit_id": "754356e9a39acc6cc6afb242d123bb57c3fb6f75",
                },
            },
        ),
        ("missing_weka", None),
    ],
    ids=[
        "stock-013",
        "stock-014-named",
        "stock-014-filename",
        "stock-014-with-matching-vcs-metadata",
        "missing-weka-loader",
    ],
)
def test_incompatible_wheels_trigger_reference_install(
    client: ModuleType,
    monkeypatch,
    tmp_path: Path,
    profile: str,
    direct_url: dict | None,
):
    # Stock 0.12/0.13 lacks --warmup-requests-per-lane, stock 0.14+ replaces
    # TurnBlockGeometry with ParentPrefixes (even if VCS metadata matches), and
    # a missing weka_synth_buf must fail loudly. All must trigger ensure_aiperf()
    # to install DEFAULT_AIPERF_REF.
    _write_stub_site(tmp_path, profile=profile, direct_url=direct_url)
    _patch_probe_site(client, monkeypatch, tmp_path)

    def fake_pip(*args: str) -> None:
        if f"aiperf @ {client.DEFAULT_AIPERF_REF}" in args:
            _write_stub_site(
                tmp_path,
                profile="reference",
                direct_url={
                    "url": "https://github.com/SemiAnalysisAI/agentx-harness.git",
                    "vcs_info": {
                        "vcs": "git",
                        "commit_id": "754356e9a39acc6cc6afb242d123bb57c3fb6f75",
                    },
                },
            )

    install = Mock(side_effect=fake_pip)
    _patch_ensure_env(client, monkeypatch, install)
    client.ensure_aiperf("http://h:1", "test-model")

    assert any(
        f"aiperf @ {client.DEFAULT_AIPERF_REF}" in call.args for call in install.call_args_list
    )


@pytest.mark.parametrize(
    ("direct_url", "ref"),
    [
        (None, ""),
        ({"url": "file:///tmp/o'brien/aiperf-0.12.0-py3-none-any.whl"}, ""),
        (
            {
                "url": "https://github.com/SemiAnalysisAI/agentx-harness.git",
                "vcs_info": {
                    "vcs": "git",
                    "commit_id": "754356e9a39acc6cc6afb242d123bb57c3fb6f75",
                },
            },
            "git+https://github.com:443/SemiAnalysisAI/agentx-harness.git"
            "@754356e9a39acc6cc6afb242d123bb57c3fb6f75",
        ),
    ],
    ids=["named-wheelhouse", "filename-wheel-with-apostrophe", "pinned-vcs-default-port"],
)
def test_agentx_fork_is_usable(
    client: ModuleType, monkeypatch, tmp_path: Path, direct_url: dict | None, ref: str
):
    _write_stub_site(tmp_path, profile="reference", direct_url=direct_url)
    _patch_probe_site(client, monkeypatch, tmp_path)
    install = Mock()
    _patch_ensure_env(client, monkeypatch, install, ref=ref)
    client.ensure_aiperf("http://h:1", "test-model")
    install.assert_not_called()


@pytest.mark.parametrize(
    ("commit_id", "ref"),
    [
        ("0" * 40, ""),
        ("", ""),
        (
            "0" * 40,
            "Git+https://github.com/SemiAnalysisAI/agentx-harness.git"
            "@754356e9a39acc6cc6afb242d123bb57c3fb6f75#subdirectory=.",
        ),
    ],
    ids=["wrong-sha", "empty-sha", "wrong-sha-mixed-scheme-fragment"],
)
def test_vcs_commit_mismatch_is_not_usable(
    client: ModuleType, monkeypatch, tmp_path: Path, commit_id: str, ref: str
):
    _write_stub_site(
        tmp_path,
        profile="reference",
        direct_url={
            "url": "https://github.com/SemiAnalysisAI/agentx-harness.git",
            "vcs_info": {"vcs": "git", "commit_id": commit_id},
        },
    )
    if ref:
        monkeypatch.setenv("AGENTX_AIPERF_REF", ref)
    else:
        monkeypatch.delenv("AGENTX_AIPERF_REF", raising=False)
    usable, log = _probe(client, monkeypatch, tmp_path)
    assert not usable
    assert "!= pinned" in log


def test_fork_without_the_scenario_is_reported(client: ModuleType, monkeypatch, tmp_path: Path):
    _write_stub_site(tmp_path, profile="reference")
    registry = tmp_path / "aiperf" / "common" / "scenario" / "registry.py"
    registry.write_text("def get_scenario(name):\n    raise KeyError(name)\n")
    usable, log = _probe(client, monkeypatch, tmp_path)
    assert not usable
    assert client.AGENTX_SCENARIO in log


def test_fork_with_old_datasets_is_not_usable(client: ModuleType, monkeypatch, tmp_path: Path):
    _write_stub_site(tmp_path, profile="reference", datasets_version="3.1.0")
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
    ok_stdout = json.dumps({"direct_url": None, "has_reference_weka": True}) + "\n"
    after_install = (
        subprocess.CompletedProcess([], 0, stdout=ok_stdout) if recovered_after_install else timeout
    )
    run = Mock(side_effect=[timeout, after_install])
    install = Mock()
    monkeypatch.setattr(client.subprocess, "run", run)
    heartbeat = _patch_ensure_env(client, monkeypatch, install)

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
