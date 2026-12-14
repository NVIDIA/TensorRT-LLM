# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the boundary between an integrated checkout and acceptance."""

import contextlib
import json
import re
import shlex
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from agent_flow.workflows.trtllm_modeling_v2 import cli
from agent_flow.workflows.trtllm_modeling_v2.checks import e2e
from agent_flow.workflows.trtllm_modeling_v2.infra.compute.commands import CommandResult
from agent_flow.workflows.trtllm_modeling_v2.run import native_accept
from agent_flow.workflows.trtllm_modeling_v2.run.records.state import STATE_FILENAME, load_state
from agent_flow.workflows.trtllm_modeling_v2.run.validation import completion, contract
from agent_flow.workflows.trtllm_modeling_v2.run.workspace import ownership
from agent_flow.workflows.trtllm_modeling_v2.spec import intake

from ._helpers import _git, e2e_answer, healthy_smi


def test_local_snapshot_observes_the_package_actually_loaded(tmp_path, monkeypatch):
    from agent_flow.workflows.trtllm_modeling_v2.checks.check_runtime import default_shell_runner
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute import ledger
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute.environment import RunEnvironment
    from agent_flow.workflows.trtllm_modeling_v2.run.validation.test_jobs import SessionJobs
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
        jobs = SessionJobs(RunEnvironment("local", sys.executable), "delivery")
        with ledger.JobLedger(tmp_path / "jobs").scope(code):
            rc, _ = jobs(shlex.join([sys.executable, "-B", "-c", code]), target)
            assert (rc == 0) == (not pin.void())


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


def _integrated(repo: Path, task_file: Path) -> str:
    """``repo`` as an agent leaves it: the target and its generated e2e test committed; HEAD."""
    spec = yaml.safe_load(task_file.read_text())
    spec["profile"] = "bringup"
    spec.pop("agents", None)
    task_file.write_text(yaml.safe_dump(spec))
    _git(repo, "init", "-b", "main")
    _git(repo, "commit", "--allow-empty", "-sm", "base")
    _git(repo, "checkout", "-b", "target")
    assert intake.main(["e2e", "--task", str(task_file)]) == 0
    _git(repo, "add", ".")
    _git(repo, "commit", "-sm", "integrated target")
    return _git(repo, "rev-parse", "HEAD")


def test_intake_writes_the_generated_test_a_run_would(repo: Path, task_file: Path, capsys) -> None:
    head = _integrated(repo, task_file)
    _, cases_path = e2e.generated_paths("gpt_oss", "gpt_oss_120b__sm_103__tp1")
    cases = yaml.safe_load((repo / cases_path).read_text())
    assert [c["id"] for c in cases["cases"]] == ["core-e2e-tp1"]
    assert cases["cases"][0]["llm"]["modeling_v2"] == "require"
    # Written again from the same spec, nothing changes.
    assert intake.main(["e2e", "--task", str(task_file)]) == 0
    assert "already current" in capsys.readouterr().out
    assert _git(repo, "status", "--porcelain") == "" and _git(repo, "rev-parse", "HEAD") == head


@pytest.mark.parametrize("change", ["missing", "edited", "spec changed", "reformatted"])
def test_accept_measures_only_the_generated_test_the_spec_gives(
    tmp_path: Path, repo: Path, task_file: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    _integrated(repo, task_file)
    _, cases_path = e2e.generated_paths("gpt_oss", "gpt_oss_120b__sm_103__tp1")
    if change == "missing":
        _git(repo, "rm", "-q", cases_path)
    elif change in ("edited", "reformatted"):
        cases = yaml.safe_load((repo / cases_path).read_text())
        if change == "edited":
            cases["cases"][0]["llm"]["max_batch_size"] = 1
        # Another formatter's spelling, with the same data when only reformatted.
        (repo / cases_path).write_text(
            "# reformatted\n" + yaml.safe_dump(cases, default_flow_style=True, width=60)
        )
        _git(repo, "add", cases_path)
    else:
        spec = yaml.safe_load(task_file.read_text())
        spec["accuracy"]["evaluator_kwargs"] = {"apply_chat_template": True}
        task_file.write_text(yaml.safe_dump(spec))
    if change != "spec changed":
        _git(repo, "commit", "-qsm", "after the generated test")

    class Measured(Exception):
        pass

    def device(*args, **kwargs):
        raise Measured

    monkeypatch.setattr(native_accept.bootstrap, "prepare_environment", device)
    run = ["accept", "--task", str(task_file), "--workspace", str(tmp_path / "evidence")]
    if change == "reformatted":
        with pytest.raises(Measured):
            cli.main(run)
        return
    with pytest.raises(SystemExit) as exit_code:
        cli.main(run)
    assert exit_code.value.code == 2
    assert not contract.ContractStatus.load(tmp_path / "evidence").verdicts


@pytest.mark.parametrize(
    "case",
    [
        "pass",
        "no origin",
        "no score",
        "void",
        "tests failed",
        "no tests",
        "head moved",
        "task changed",
        "copy changed",
        "base moved",
        "snapshot edited",
    ],
)
def test_cold_cli_uses_measured_snapshot_then_delivery(
    tmp_path: Path, repo: Path, task_file: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.checks.delivery import Check
    from agent_flow.workflows.trtllm_modeling_v2.run.orchestrator import GraphOrchestrator

    head = _integrated(repo, task_file)
    workspace = tmp_path / "evidence"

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
        if case == "void":
            # A foreign checkout import makes CheckTree stamp the result void.
            text += (
                "[mv2flow-resolve] module=tensorrt_llm origin=/foreign/tensorrt_llm/__init__.py\n"
            )
        return CommandResult(returncode=0, stdout=text)

    measured = Mock(side_effect=shell)
    monkeypatch.setattr(
        native_accept,
        "TrtllmModelingV2Workflow",
        lambda path: workflow_cls(path, command_runner=healthy_smi(), shell_runner=measured),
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
        if case in ("task changed", "copy changed"):
            path = task_file if case == "task changed" else workflow.task_path
            data = yaml.safe_load(path.read_text())
            data["environment"]["env"]["NCCL_ALGO"] = "Tree"
            path.write_text(yaml.safe_dump(data))
        if case == "base moved":
            _git(repo, "branch", "-f", "main", head)
        if case == "snapshot edited":
            _, cases = e2e.generated_paths("gpt_oss", "gpt_oss_120b__sm_103__tp1")
            (tree / cases).unlink()
            (tree / cases).write_text("cases: []\n")
        return Check("tests", case != "tests failed", "test boundary")

    monkeypatch.setattr(completion, "tests_check", delivered_tests)
    with pytest.raises(SystemExit) as exit_code:
        cli.main(["accept", "--task", str(task_file), "--workspace", str(workspace)])
    assert measured.call_count == 1
    ok_cases = {"pass", "no tests"}
    refused_cases = {"no origin", "void"}
    assert (exit_code.value.code == 0) == (case in ok_cases)
    if case in refused_cases:
        assert exit_code.value.code == 2
    status = contract.ContractStatus.load(workspace)
    if case in refused_cases:
        assert not status.verdicts
    else:
        assert len(status.verdicts) == 1
        v = status.verdicts[0]
        assert v.inputs and v.marker and v.imported == [head]
        assert v.passed == (case != "no score")
    assert delivery_jobs == ([] if case in (refused_cases | {"no score"}) else [head])
    assert (load_state(workspace / STATE_FILENAME).verdict == "delivered") == (case in ok_cases)
    if case == "void":
        with pytest.raises(ValueError, match="local acceptance cannot reattach"):
            native_accept.accept(task_file, workspace)
    if case in ok_cases:
        assert contract.bringup_milestone(workspace).sha == head
        assert contract.latest_milestone(workspace).sha == head
    assert not (workspace / "graph.yaml").exists()


class _Session:
    """A session of two nodes of four on ``spool``: it answers each job as the e2e test does.

    Its one thread moves every queued job to done with the generated test's results and
    report and the snapshot's import line, as a watcher would; ``lose_after`` jobs in, it
    ends the acceptance's process the moment that job is queued (the job runs on).
    """

    def __init__(self, spool: Path, tree: Path, lose_after: int | None = None) -> None:
        from agent_flow.workflows.trtllm_modeling_v2.infra.compute.scheduler import SpoolPaths

        self.paths = SpoolPaths(spool)
        self.paths.ensure()
        self.tree = tree
        self.ran: list[str] = []
        self.lose_after = lose_after

    def beat(self) -> None:
        for name in ("node0", "node1", "lead"):
            record = {
                "alive_epoch": time.time(),
                "devices": ["0", "1", "2", "3"],
                "slurm_job": "123",
                "watcher": name,
                "lead": name == "lead",
            }
            (self.paths.watchers / f"{name}.json").write_text(json.dumps(record))

    def run_pending(self) -> None:
        for script in sorted(self.paths.pending.glob("*.sh")):
            name, text = script.stem, script.read_text()
            body = text.split("\n", 2)[-1]
            answer = e2e_answer(body) if "test_e2e[" in body else CommandResult(0, "ok\n")
            out = answer.stdout + (
                f"[mv2flow-resolve] module=tensorrt_llm origin={self.tree}/tensorrt_llm/__init__.py\n"
            )
            token = re.search(r"token=(\S+)", text).group(1)
            script.rename(self.paths.done / script.name)
            self.paths.log(name).write_text(out)
            record = {"name": name, "token": token, "rc": answer.returncode}
            self.paths.record(name).write_text(json.dumps(record))
            self.paths.receipt(name).write_text(f"{answer.returncode}\n")
            self.ran.append(name)


def _two_nodes(task_file: Path, spool: Path) -> None:
    spec = yaml.safe_load(task_file.read_text())
    spec["parallel"] = "tep8"
    spec["target"]["parallel_segment"] = "tp1"
    spec["environment"].update(
        kind="session_spool",
        spool=str(spool),
        gpus_per_node=4,
        sessions=[{"name": "gates", "spool": str(spool), "nodes": 2}],
        step_args=["--container-name=mv2flow"],
    )
    task_file.write_text(yaml.safe_dump(spec))


def test_two_node_accept_reattaches_to_its_job_after_the_process_is_lost(
    tmp_path: Path, repo: Path, task_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.checks.delivery import Check
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute import spoolctl

    spool = tmp_path / "spool"
    spool.mkdir()
    _two_nodes(task_file, spool)
    head = _integrated(repo, task_file)
    workspace = tmp_path / "evidence"
    session = _Session(spool, workspace / "snapshots" / head)
    session.beat()
    real_queue = spoolctl.queue_job
    queued: list[str] = []

    def queue(root, name, script, **kwargs):
        queued.append(name)
        real_queue(root, name, script, **kwargs)
        if len(queued) == 1:
            raise KeyboardInterrupt  # the acceptance's process is lost with its job queued

    def wait(root, name, **kwargs):
        session.beat()
        session.run_pending()
        return real_wait(root, name, **{**kwargs, "poll_s": 0.01})

    real_wait = spoolctl.wait_for_job
    monkeypatch.setattr(spoolctl, "queue_job", queue)
    monkeypatch.setattr(spoolctl, "wait_for_job", wait)
    workflow_cls = native_accept.TrtllmModelingV2Workflow
    monkeypatch.setattr(
        native_accept,
        "TrtllmModelingV2Workflow",
        lambda path: workflow_cls(path, command_runner=healthy_smi()),
    )
    monkeypatch.setattr(
        completion,
        "tests_check",
        lambda workflow, report, *, run=False: (
            Check("tests", True, "test boundary") if run else None
        ),
    )
    run = ["accept", "--task", str(task_file), "--workspace", str(workspace)]
    with pytest.raises(KeyboardInterrupt):
        cli.main(run)
    assert len(queued) == 1 and not contract.ContractStatus.load(workspace).verdicts
    original = (workspace / "task.yaml").read_text()
    # Neither repeated retries nor editing the workspace's copy may overwrite the pin.
    changed = yaml.safe_load(original)
    changed["environment"]["env"]["NCCL_ALGO"] = "Tree"
    (workspace / "task.yaml").write_text(yaml.safe_dump(changed))
    for _ in range(2):
        with pytest.raises(ValueError, match="inputs changed"):
            native_accept.accept(workspace / "task.yaml", workspace)
    (workspace / "task.yaml").write_text("# same resolved task\n" + original)
    with monkeypatch.context() as patch:
        patch.setattr(workflow_cls, "_target_marker", lambda self: "different-build")
        with pytest.raises(ValueError, match="native build changed"):
            native_accept.accept(task_file, workspace)
    # The same task path must not let a modified checkpoint or a different audit range through.
    weights = Path(changed["checkpoint_path"]) / "model.safetensors"
    weights.write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="inputs changed"):
        native_accept.accept(task_file, workspace)
    weights.unlink()
    snapshot = workspace / "snapshots" / head
    marker = snapshot / native_accept.snapshots.READY_FILENAME
    marker.unlink()
    with pytest.raises(ValueError, match="snapshot changed"):
        native_accept.accept(task_file, workspace)
    marker.write_text(head)
    base = _git(repo, "rev-parse", "main")
    _git(repo, "branch", "-f", "main", head)
    with pytest.raises(ValueError, match="base"):
        native_accept.accept(task_file, workspace)
    _git(repo, "branch", "-f", "main", base)
    assert len(queued) == 1 and not session.ran
    with pytest.raises(SystemExit) as exit_code:
        cli.main(run)
    assert exit_code.value.code == 0
    assert session.ran == queued, (session.ran, queued)
    [verdict] = contract.ContractStatus.load(workspace).verdicts
    assert (verdict.unit, verdict.gate, verdict.member) == ("core", "e2e", "tep8")
    assert verdict.passed and verdict.imported == [head]
    assert load_state(workspace / STATE_FILENAME).verdict == "delivered"


def test_accept_refuses_uncommitted_bytes_even_when_size_and_seconds_match(
    repo, task_file, tmp_path, monkeypatch
):
    import os

    _integrated(repo, task_file)
    file = next(repo.rglob("modeling.py"))
    os.utime(file, (1000, 1000))
    _git(repo, "update-index", "--really-refresh")
    replacement = file.with_suffix(".tmp")
    replacement.write_bytes(b"#" + file.read_bytes()[1:])
    replacement.replace(file)
    os.utime(file, (1000, 1000))
    assert _git(repo, "-c", "core.checkStat=default", "status", "--porcelain")
    monkeypatch.setattr(
        native_accept.bootstrap,
        "prepare_environment",
        lambda *a: pytest.fail("probed a dirty target"),
    )
    with pytest.raises(ValueError, match="clean, integrated HEAD"):
        native_accept.accept(task_file, tmp_path / "evidence")


def test_two_node_accept_never_resubmits_a_job_its_session_lost(
    tmp_path: Path, repo: Path, task_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute import spoolctl
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute.scheduler import SpoolPaths

    spool = tmp_path / "spool"
    spool.mkdir()
    _two_nodes(task_file, spool)
    _integrated(repo, task_file)
    workspace = tmp_path / "evidence"
    session = _Session(spool, workspace / "snapshots" / "unused")
    session.beat()
    queued: list[str] = []
    real_queue = spoolctl.queue_job

    def queue(root, name, script, **kwargs):
        queued.append(name)
        real_queue(root, name, script, **kwargs)

    def lost(root, name, **kwargs):
        # The session ended the job under it: nothing measured, no verdict.
        paths = SpoolPaths(root)
        (paths.pending / f"{name}.sh").rename(paths.done / f"{name}.sh")
        token = kwargs.get("token")
        paths.record(name).write_text(
            json.dumps({"name": name, "token": token, "rc": 1, "reason": "node_lost"})
        )
        paths.receipt(name).write_text("1\n")
        return {"name": name, "token": token, "rc": 1, "reason": "node_lost"}

    monkeypatch.setattr(spoolctl, "queue_job", queue)
    monkeypatch.setattr(spoolctl, "wait_for_job", lost)
    workflow_cls = native_accept.TrtllmModelingV2Workflow
    monkeypatch.setattr(
        native_accept,
        "TrtllmModelingV2Workflow",
        lambda path: workflow_cls(path, command_runner=healthy_smi()),
    )
    run = ["accept", "--task", str(task_file), "--workspace", str(workspace)]
    with pytest.raises(SystemExit) as exit_code:
        cli.main(run)
    assert exit_code.value.code == 2 and len(queued) == 1
    assert not contract.ContractStatus.load(workspace).verdicts
    # Run again, it finds the lost job by its record and does not queue another.
    with pytest.raises(SystemExit):
        cli.main(run)
    assert len(queued) == 1


def test_delivery_multi_batch_reattach_resumes_running_second_batch(tmp_path: Path) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.checks import test_results
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute import ledger as ledger_mod
    from agent_flow.workflows.trtllm_modeling_v2.run.validation import test_jobs

    cache = tmp_path / "cache"
    out = tmp_path / "selections"
    tree = tmp_path / "tree"
    tree.mkdir()
    commit = "a" * 40
    items = ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py"]
    book = ledger_mod.JobLedger(tmp_path / "jobs")
    calls: list[tuple[str, str]] = []

    def record_file(file: str) -> None:
        sessions = cache / test_results.SESSIONS_DIRNAME
        sessions.mkdir(parents=True, exist_ok=True)
        (sessions / f"{Path(file).stem}.json").write_text(
            json.dumps(
                {
                    "version": test_results.RECORD_VERSION,
                    "commit": commit,
                    "clean": True,
                    "env_digest": "0123456789abcdef",
                    "tests": {f"{file}::test_ok": {"outcome": "passed"}},
                    "collected": {file: ["test_ok"]},
                    "exit_code": 0,
                }
            ),
            encoding="utf-8",
        )

    interrupted = False

    def run_job(command: str, _tree: Path, timeout_s: float | None = None) -> tuple[int, str]:
        nonlocal interrupted
        entry = book.entry().name
        calls.append((entry, command))
        if "--environment" in command:
            return 0, "MV2FLOW_TEST_ENV 0123456789abcdef\n"
        if "batch-1" in entry:
            record_file("tests/test_a.py")
            return 124, "timed out after test_a\n"
        assert "batch-2" in entry
        # Simulate test_b finishing mid-batch before controller crash, and test_c finishing on reattach.
        record_file("tests/test_b.py")
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        record_file("tests/test_c.py")
        return 0, "ok\n"

    args = dict(
        cache_dir=cache,
        out=out,
        tree_at=lambda _: contextlib.nullcontext(tree),
        python="/venv/bin/python",
    )
    with pytest.raises(KeyboardInterrupt), book.scope("delivery"):
        test_jobs.record_at(commit, items, run_job=run_job, **args)
    # Restart after one file from batch 2 was already recorded.
    with book.scope("delivery"):
        results, ran_jobs, code, _ = test_jobs.record_at(commit, items, run_job=run_job, **args)
    assert code == 0 and ran_jobs == 2
    assert test_results.head_results(results, items).verdict == "CLEAN"
    assert [c[0] for c in calls[:3]] == [c[0] for c in calls[3:]]
    assert [c[1] for c in calls[:3]] == [c[1] for c in calls[3:]]

    # A terminal rejection cannot be erased by a later batch or by an already full cache.
    def rejected(command, tree, timeout_s=None):
        if "--environment" in command:
            return run_job(command, tree, timeout_s)
        assert "batch-1" in command
        return 217, "mixed_checkout"

    args["run_job"] = rejected
    with book.scope("delivery"):
        _, ran_jobs, code, _ = test_jobs.record_at(commit, items, **args)
        assert (ran_jobs, code) == (1, 217)
    (out / f"{commit[:12]}.batch-1.txt").unlink()
    with book.scope("delivery"), book.scope("batch-1"):
        book.directory.mkdir(exist_ok=True)
        book.entry().write_text("{}")
    with pytest.raises(ledger_mod.JobUnknown, match="selection"), book.scope("delivery"):
        test_jobs.record_at(commit, items, **args)
