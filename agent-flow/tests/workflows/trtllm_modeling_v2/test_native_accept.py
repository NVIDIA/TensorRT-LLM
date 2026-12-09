# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the boundary between an integrated checkout and acceptance."""

import json
import shlex
import sys
from pathlib import Path

import pytest
import yaml

from agent_flow.workflows.trtllm_modeling_v2 import cli
from agent_flow.workflows.trtllm_modeling_v2.checks import e2e
from agent_flow.workflows.trtllm_modeling_v2.run import native_accept
from agent_flow.workflows.trtllm_modeling_v2.run.records.state import STATE_FILENAME, load_state
from agent_flow.workflows.trtllm_modeling_v2.run.validation import completion, contract
from agent_flow.workflows.trtllm_modeling_v2.run.workspace import ownership

from ._helpers import _git, e2e_answer, healthy_smi


def test_local_snapshot_observes_the_package_actually_loaded(tmp_path, monkeypatch):
    from agent_flow.workflows.trtllm_modeling_v2.checks.check_runtime import default_shell_runner
    from agent_flow.workflows.trtllm_modeling_v2.run.workspace.snapshots import CheckTree

    monkeypatch.delenv("MV2FLOW_RESOLVE_LOG", raising=False)
    target, other = tmp_path / "snapshot", tmp_path / "other"
    for tree in (target, other):
        package = tree / "tensorrt_llm"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
    sha = "1" * 40
    for code, origin in (
        ("import tensorrt_llm", (sha,)),
        (f"import sys; sys.path.insert(0, {str(other)!r}); import tensorrt_llm", (str(other),)),
        ("pass", ()),
    ):
        pin = CheckTree(sha, target)
        result = pin.runner(default_shell_runner)(
            shlex.join([sys.executable, "-B", "-c", code]), {"PYTHONPATH": ""}, 10
        )
        assert result.ok and pin.imported() == origin
        assert bool(pin.void()) == (origin == (str(other),))


@pytest.mark.parametrize("leftover", [contract.STATUS_FILENAME, "graph.yaml", "turns", "unknown"])
def test_accept_never_adopts_old_or_unknown_state(tmp_path: Path, leftover: str) -> None:
    old = tmp_path / leftover
    old.write_text("unreadable old state")
    with pytest.raises(ValueError, match="cold workspace"):
        native_accept.accept(tmp_path / "no-task", tmp_path)
    assert old.read_text() == "unreadable old state"
    assert not (tmp_path / ownership.NATIVE).exists()


def test_workspace_ownership_is_shared_with_planner(tmp_path: Path) -> None:
    with ownership.claim(tmp_path):
        with pytest.raises(BlockingIOError):
            native_accept.accept(tmp_path / "no-task", tmp_path)
        with pytest.raises(SystemExit) as busy:
            cli._claim_workspace(tmp_path)
        assert busy.value.code != 0
    (tmp_path / ownership.NATIVE).touch()
    with pytest.raises(SystemExit) as old_native:
        cli._claim_workspace(tmp_path)
    assert old_native.value.code != 0


@pytest.mark.parametrize("option", [["--tree", "."], ["--mode", "off"]])
def test_debug_flags_cannot_record(tmp_path: Path, option: list[str]) -> None:
    with pytest.raises(SystemExit) as debug:
        cli.main(["accept", "--task", "task.yaml", "--workspace", str(tmp_path), *option])
    assert debug.value.code == 2
    assert not (tmp_path / contract.STATUS_FILENAME).exists()


@pytest.mark.parametrize(
    "case", ["pass", "no origin", "no score", "tests failed", "no tests", "head moved"]
)
def test_cold_cli_uses_measured_snapshot_then_delivery(
    tmp_path: Path, repo: Path, task_file: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    # A single real contract check and a real Git snapshot. Stub only the device/command
    # boundary and the delivered-test job; this exercises wiring, not model correctness.
    from agent_flow.workflows.trtllm_modeling_v2.checks.delivery import Check
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute.commands import CommandResult
    from agent_flow.workflows.trtllm_modeling_v2.run.orchestrator import GraphOrchestrator

    _git(repo, "init", "-b", "main")
    _git(repo, "commit", "--allow-empty", "-sm", "base")
    _git(repo, "checkout", "-b", "target")
    _git(repo, "add", ".")
    _git(repo, "commit", "-sm", "integrated target")
    head = _git(repo, "rev-parse", "HEAD")
    workspace = tmp_path / "evidence"
    spec = yaml.safe_load(task_file.read_text())
    spec["profile"] = "bringup"
    spec.pop("agents", None)
    task_file.write_text(yaml.safe_dump(spec))

    def forbidden(*args, **kwargs):
        pytest.fail("native acceptance entered the agent/graph path")

    monkeypatch.setattr(GraphOrchestrator, "run", forbidden)
    monkeypatch.setattr(native_accept.bootstrap, "_prove_agents", forbidden)
    workflow_cls = native_accept.TrtllmModelingV2Workflow
    monkeypatch.setattr(workflow_cls, "_make_agent", forbidden)
    tree = workspace / "snapshots" / head

    def shell(command, env=None, timeout=0):
        # The core e2e check runs the case of the generated pytest test, from the snapshot.
        assert str(tree) in command and tree.is_dir()
        assert "test_e2e[core-e2e-tp1]" in command and "--junitxml" in command
        answer = e2e_answer(command)
        if case == "no score":
            results = Path(shlex.split(command.split(f"{e2e.RESULTS_ENV}=", 1)[1])[0])
            lines = results.read_text().splitlines()
            results.write_text(
                "".join(f"{x}\n" for x in lines if json.loads(x)["kind"] != "benchmark")
            )
        text = answer.stdout
        if case != "no origin":
            text += (
                f"[mv2flow-resolve] module=tensorrt_llm origin={tree}/tensorrt_llm/__init__.py\n"
            )
        return CommandResult(returncode=0, stdout=text)

    monkeypatch.setattr(
        native_accept,
        "TrtllmModelingV2Workflow",
        lambda path: workflow_cls(path, command_runner=healthy_smi(), shell_runner=shell),
    )
    delivery_jobs = []

    def delivered_tests(workflow, report, *, run=False):
        if not run:
            return None
        delivery_jobs.append(workflow._head())
        if case == "no tests":
            return None
        if case == "head moved":
            _git(repo, "commit", "--allow-empty", "-sm", "concurrent integration")
        return Check("tests", case != "tests failed", "test boundary")

    monkeypatch.setattr(completion, "tests_check", delivered_tests)
    with pytest.raises(SystemExit) as exit_code:
        cli.main(["accept", "--task", str(task_file), "--workspace", str(workspace)])
    assert (exit_code.value.code == 0) == (case == "pass")
    status = contract.ContractStatus.load(workspace)
    if case == "no origin":
        assert not status.verdicts
    else:
        assert len(status.verdicts) == 1
        v = status.verdicts[0]
        assert v.inputs and v.marker and v.imported == [head]
        assert v.passed == (case != "no score")
    assert delivery_jobs == ([] if case in {"no origin", "no score"} else [head])
    assert (load_state(workspace / STATE_FILENAME).verdict == "delivered") == (case == "pass")
    if case == "pass":
        assert contract.bringup_milestone(workspace).sha == head
        assert contract.latest_milestone(workspace).sha == head
    assert not (workspace / "graph.yaml").exists()
