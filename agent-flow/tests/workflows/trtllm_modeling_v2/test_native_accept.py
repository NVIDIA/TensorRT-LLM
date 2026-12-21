# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the boundary between an integrated checkout and acceptance."""

import contextlib
import os
import shlex
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import yaml

from agent_flow.workflows.trtllm_modeling_v2 import cli
from agent_flow.workflows.trtllm_modeling_v2.checks import delivery, e2e, test_results
from agent_flow.workflows.trtllm_modeling_v2.checks.harness import test_driver
from agent_flow.workflows.trtllm_modeling_v2.infra.compute import scheduler, spoolctl
from agent_flow.workflows.trtllm_modeling_v2.infra.compute.commands import CommandResult
from agent_flow.workflows.trtllm_modeling_v2.infra.files import write_json_atomic
from agent_flow.workflows.trtllm_modeling_v2.run import native_accept
from agent_flow.workflows.trtllm_modeling_v2.run.records.state import STATE_FILENAME, load_state
from agent_flow.workflows.trtllm_modeling_v2.run.validation import completion, contract, test_jobs
from agent_flow.workflows.trtllm_modeling_v2.run.workflow import TrtllmModelingV2Workflow
from agent_flow.workflows.trtllm_modeling_v2.run.workspace import ownership
from agent_flow.workflows.trtllm_modeling_v2.spec import intake

from ._helpers import TARGET_REL, _git, e2e_answer, healthy_smi

CASES = e2e.generated_paths("gpt_oss", TARGET_REL)[1]


def _accept(task: Path, workspace: Path, *options: str) -> int:
    with pytest.raises(SystemExit) as result:
        cli.main(["accept", "--task", str(task), "--workspace", str(workspace), *options])
    return result.value.code


def _origin(tree: Path) -> str:
    return f"[mv2flow-resolve] module=tensorrt_llm origin={tree}/tensorrt_llm/__init__.py\n"


def test_local_snapshot_observes_the_package_actually_loaded(tmp_path, monkeypatch):
    from agent_flow.workflows.trtllm_modeling_v2.checks.check_runtime import default_shell_runner
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute.environment import RunEnvironment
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
        command = shlex.join([sys.executable, "-B", "-c", code])
        result = pin.runner(default_shell_runner)(command, {"PYTHONPATH": ""}, 10)
        assert result.ok and pin.imported() == origin
        assert bool(pin.void()) == (origin == (str(other),))
        jobs = test_jobs.SessionJobs(
            RunEnvironment("local", sys.executable), "delivery", resolve_dir=tmp_path / "jobs"
        )
        rc, _ = jobs(command, target)
        assert (rc == 0) == (not pin.void())


def test_accept_never_adopts_old_state(tmp_path: Path) -> None:
    old = tmp_path / contract.STATUS_FILENAME
    old.write_text("unreadable old state")
    with pytest.raises(ValueError, match="new evidence directory"):
        native_accept.accept(tmp_path / "no-task", tmp_path)
    assert old.read_text() == "unreadable old state"
    assert not (tmp_path / ownership.NATIVE).exists()


def test_a_boot_image_outside_the_checkout_is_a_check_input(tmp_path, task_file):
    task = native_accept.load_run_task(task_file, tmp_path / "evidence")
    image = tmp_path / "images" / "probe.png"
    image.parent.mkdir()
    image.write_bytes(b"one")
    task["accuracy"]["boot"] = {"prompts": [{"prompt": "Describe it.", "images": [str(image)]}]}

    def inputs():
        return [c.inputs for c in contract.compile_contract(task, 1).required()]

    before = inputs()
    # Use a distinct byte length so back-to-back in-place writes within one coarse
    # filesystem mtime jiffy (e.g. 4 ms on overlayfs) never collide in _DIGESTS.
    image.write_bytes(b"second")
    assert inputs() != before


def test_same_stat_overwrite_still_updates_external_check_input(
    tmp_path: Path, task_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = native_accept.load_run_task(task_file, tmp_path / "evidence")
    image = tmp_path / "images" / "probe.png"
    image.parent.mkdir()
    image.write_bytes(b"one")
    task["accuracy"]["boot"] = {"prompts": [{"prompt": "Describe it.", "images": [str(image)]}]}
    resolved = image.resolve()
    frozen_stat = resolved.stat()
    real_stat = Path.stat

    def same_tick_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if self == image or self == resolved:
            return frozen_stat
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", same_tick_stat)

    def inputs() -> list[str]:
        return [c.inputs for c in contract.compile_contract(task, 1).required()]

    [test] = contract.run_tests(task, 1)
    before = inputs()
    direct_before = contract.check_inputs(task, test, "tp1", ())
    assert inputs() == before
    assert contract.check_inputs(task, test, "tp1", ()) == direct_before
    image.write_bytes(b"two")
    assert inputs() != before
    assert contract.check_inputs(task, test, "tp1", ()) != direct_before


def test_mid_compile_external_input_replacement_updates_later_member(
    tmp_path: Path, task_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = native_accept.load_run_task(task_file, tmp_path / "evidence")
    task["parallel"] = "unified"
    task["members"] = ["tep4", "dep4"]
    image = tmp_path / "images" / "probe.png"
    image.parent.mkdir()
    image.write_bytes(b"old-content")
    task["accuracy"]["boot"] = {"prompts": [{"prompt": "Describe it.", "images": [str(image)]}]}

    before = contract.compile_contract(task, 4)
    first, second = before.required()
    verdicts = [
        contract.Verdict(
            unit=c.unit,
            gate=c.gate,
            member=c.member,
            passed=True,
            marker="m1",
            inputs=c.inputs,
            measured=85.6,
        )
        for c in (first, second)
    ]
    assert contract.evaluate(before, verdicts, marker="m1").holds

    resolved = image.resolve()
    real_open = Path.open
    reads = 0

    @contextlib.contextmanager
    def replace_after_first_read(self: Path, *args: Any, **kwargs: Any) -> Iterator[Any]:
        nonlocal reads
        with real_open(self, *args, **kwargs) as handle:
            yield handle
        if self == resolved:
            reads += 1
            if reads == 1:
                replacement = image.with_suffix(".new")
                replacement.write_bytes(b"new")
                replacement.replace(image)

    monkeypatch.setattr(Path, "open", replace_after_first_read)
    after = contract.compile_contract(task, 4)
    evaluation = contract.evaluate(after, verdicts, marker="m1")
    assert not evaluation.holds
    assert [c.key for c in evaluation.passed] == [first.key]
    assert [c.key for c in evaluation.missing] == [second.key]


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
    assert _accept(Path("task.yaml"), tmp_path, *option) == 2
    assert not (tmp_path / contract.STATUS_FILENAME).exists()


def _integrated(repo: Path, task_file: Path, *, spool: Path | None = None) -> str:
    """A committed test and target, without graph agents or a device."""
    spec = yaml.safe_load(task_file.read_text())
    spec["profile"] = "bringup"
    # Acceptance starts no agent: neither agent settings nor its scratch directory.
    spec.pop("agents", None)
    spec["environment"]["env"].pop("CLAUDE_CODE_TMPDIR", None)
    if spool:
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
    _git(repo, "init", "-b", "main")
    _git(repo, "commit", "--allow-empty", "-sm", "base")
    _git(repo, "checkout", "-b", "target")
    assert intake.main(["e2e", "--task", str(task_file)]) == 0
    _git(repo, "add", ".")
    _git(repo, "commit", "-sm", "integrated target")
    return _git(repo, "rev-parse", "HEAD")


def test_intake_writes_the_generated_test_a_run_would(repo, task_file, capsys):
    head = _integrated(repo, task_file)
    [case] = yaml.safe_load((repo / CASES).read_text())["cases"]
    assert case["id"] == "core-e2e-tp1" and case["llm"]["modeling_v2"] == "require"
    assert intake.main(["e2e", "--task", str(task_file)]) == 0
    assert "already current" in capsys.readouterr().out
    assert not _git(repo, "status", "--porcelain") and _git(repo, "rev-parse", "HEAD") == head


@pytest.mark.parametrize("change", ["missing", "edited", "spec changed", "reformatted"])
def test_generated_cases_checked_before_device(tmp_path, repo, task_file, monkeypatch, change):
    _integrated(repo, task_file)
    if change == "spec changed":
        spec = yaml.safe_load(task_file.read_text())
        spec["accuracy"]["evaluator_kwargs"] = {"apply_chat_template": True}
        task_file.write_text(yaml.safe_dump(spec))
    elif change == "missing":
        _git(repo, "rm", "-q", CASES)
    else:
        cases = yaml.safe_load((repo / CASES).read_text())
        if change == "edited":
            cases["cases"][0]["llm"]["max_batch_size"] = 1
        (repo / CASES).write_text("# formatted\n" + yaml.safe_dump(cases, default_flow_style=True))
        _git(repo, "add", CASES)
    if change != "spec changed":
        _git(repo, "commit", "-qsm", "after the generated test")

    probe = Mock(return_value=None)
    monkeypatch.setattr(native_accept.bootstrap, "prepare_environment", probe)
    workspace = tmp_path / "evidence"
    # A valid reformat reaches the stub preflight (exit 1); stale cases are refused (2).
    assert _accept(task_file, workspace) == (1 if change == "reformatted" else 2)
    assert probe.called == (change == "reformatted")
    assert not contract.ContractStatus.load(workspace).verdicts


@pytest.fixture
def local_run(tmp_path, repo, task_file, monkeypatch):
    from agent_flow.workflows.trtllm_modeling_v2.run.orchestrator import GraphOrchestrator

    head = _integrated(repo, task_file)
    workspace = tmp_path / "evidence"
    tree = workspace / "snapshots" / head
    context_cls = native_accept.VerificationContext
    forbidden = Mock(side_effect=AssertionError("accept entered the agent/graph path"))
    monkeypatch.setattr(GraphOrchestrator, "run", forbidden)
    monkeypatch.setattr(native_accept.bootstrap, "_prove_agents", forbidden)
    monkeypatch.setattr(TrtllmModelingV2Workflow, "__init__", forbidden)

    def shell(command, env=None, timeout=0):
        assert str(tree) in command and tree.is_dir()
        assert "test_e2e[core-e2e-tp1]" in command and "--junitxml" in command
        e2e_answer(command, **scores)
        return measured.return_value

    scores = {}
    measured = Mock(side_effect=shell, return_value=CommandResult(0, _origin(tree)))

    def context(path):
        return context_cls(path, command_runner=healthy_smi(), shell_runner=measured)

    monkeypatch.setattr(native_accept, "VerificationContext", context)
    yield workspace, tree, measured, scores
    measured.assert_called_once()
    forbidden.assert_not_called()
    assert not (workspace / "graph.yaml").exists()


@pytest.mark.parametrize(
    "case", ["pass", "no tests", "tests failed", "no score", "no origin", "void"]
)
def test_cold_acceptance_requires_gate_and_delivery(local_run, task_file, monkeypatch, case):
    workspace, tree, measured, scores = local_run
    if case == "no origin":
        measured.return_value = CommandResult(0, "")
    elif case == "void":
        measured.return_value = CommandResult(0, _origin(tree) + _origin(tree.parent))
    elif case == "no score":
        scores["score"] = None
    checks = Mock(
        return_value=None
        if case == "no tests"
        else delivery.Check("tests", case != "tests failed", "result")
    )
    monkeypatch.setattr(completion, "tests_check", checks)
    passed = case in ("pass", "no tests")
    refused = case in ("no origin", "void")
    assert _accept(task_file, workspace) == (2 if refused else int(not passed))
    assert checks.call_count == int(not refused and case != "no score")
    status = contract.ContractStatus.load(workspace)
    if refused:
        assert not status.verdicts
        with pytest.raises(ValueError, match="not resumed"):
            native_accept.accept(task_file, workspace)
        return
    [v] = status.verdicts
    assert v.inputs and v.marker and v.imported == [tree.name]
    assert v.passed == (case != "no score")
    assert (load_state(workspace / STATE_FILENAME).verdict == "delivered") == passed
    if passed:
        assert contract.bringup_milestone(workspace).sha == tree.name
        assert contract.latest_milestone(workspace).sha == tree.name


@pytest.mark.parametrize("change", ["HEAD", "base", "snapshot", "task"])
def test_changes_during_delivery_block_acceptance(local_run, repo, task_file, monkeypatch, change):
    workspace, tree, _, _ = local_run

    def delivered(context, report, *, run):
        assert run
        if change == "HEAD":
            _git(repo, "commit", "--allow-empty", "-sm", "concurrent integration")
        elif change == "base":
            _git(repo, "branch", "-f", "main", tree.name)
        elif change == "snapshot":
            (tree / CASES).unlink()
            (tree / CASES).write_text("cases: []\n")
        else:
            # The checks are judged by what each read when it ran, not by the file afterwards.
            _change_task(task_file)
        return delivery.Check("tests", True, "passed")

    monkeypatch.setattr(completion, "tests_check", delivered)
    blocked = change != "task"
    assert _accept(task_file, workspace) == int(blocked)
    verdict = load_state(workspace / STATE_FILENAME).verdict
    assert verdict == ("delivery-failed" if blocked else "delivered")
    assert bool(contract.latest_milestone(workspace)) is not blocked


def _change_task(path: Path) -> None:
    data = yaml.safe_load(path.read_text())
    data["environment"]["env"]["NCCL_ALGO"] = "Tree"
    path.write_text(yaml.safe_dump(data))


@pytest.fixture
def two_nodes(tmp_path, repo, task_file, monkeypatch):
    """A two-node acceptance on a spool whose watchers are alive."""
    paths = scheduler.SpoolPaths(tmp_path / "spool")
    paths.ensure()
    head = _integrated(repo, task_file, spool=paths.root)
    for name in ("node0", "node1", "lead"):
        write_json_atomic(
            paths.watchers / f"{name}.json",
            dict(
                alive_epoch=time.time(),
                devices=list("0123"),
                slurm_job="123",
                watcher=name,
                lead=name == "lead",
            ),
        )
    monkeypatch.setattr(completion, "tests_check", lambda *a, **kw: None)
    return paths, head, tmp_path / "evidence"


def _finish(paths, name: str, token: str, rc: int, reason: str) -> None:
    (paths.pending / f"{name}.sh").rename(paths.done / f"{name}.sh")
    write_json_atomic(paths.record(name), dict(name=name, token=token, rc=rc, reason=reason))
    paths.receipt(name).write_text(f"{rc}\n")


def test_two_node_acceptance_runs_one_engine_across_the_nodes(two_nodes, task_file, monkeypatch):
    paths, head, workspace = two_nodes
    tree = workspace / "snapshots" / head
    wait = spoolctl.wait_for_job

    def answered(spool, name, **kwargs):
        text = (paths.pending / f"{name}.sh").read_text()
        job = scheduler.job_spec_from_script(name, text)
        assert job.nodes == 2 and job.lead and job.tree == str(tree)
        paths.log(name).write_text(e2e_answer(text).stdout + _origin(tree))
        _finish(paths, name, kwargs["token"], 0, "exit")
        return wait(spool, name, **kwargs)

    monkeypatch.setattr(spoolctl, "wait_for_job", answered)
    assert _accept(task_file, workspace) == 0
    [verdict] = contract.ContractStatus.load(workspace).verdicts
    assert (verdict.unit, verdict.gate, verdict.member) == ("core", "e2e", "tep8")
    assert verdict.passed and verdict.imported == [head]
    assert load_state(workspace / STATE_FILENAME).verdict == "delivered"


@pytest.mark.parametrize("lost", [False, True], ids=["interrupted", "node-lost"])
def test_an_acceptance_measures_once_and_is_never_resumed(two_nodes, task_file, monkeypatch, lost):
    paths, _, workspace = two_nodes
    submit = spoolctl.queue_job
    queue = Mock(side_effect=submit)
    monkeypatch.setattr(spoolctl, "queue_job", queue)
    wait = spoolctl.wait_for_job

    def interrupted(spool, name, **kwargs):
        if not lost:
            raise KeyboardInterrupt
        _finish(paths, name, kwargs["token"], scheduler.RC_NODE_LOST, "node_lost")
        return wait(spool, name, **kwargs)

    monkeypatch.setattr(spoolctl, "wait_for_job", interrupted)
    if lost:
        # A job its session lost is unconfirmed: no verdict, and nothing submitted again.
        assert _accept(task_file, workspace) == 2
    else:
        with pytest.raises(KeyboardInterrupt):
            _accept(task_file, workspace)
    [name] = [call.args[1] for call in queue.call_args_list]
    # The journal names the job where it was queued, so the operator can find it.
    assert f"{name} queued on {paths.root}" in (workspace / "journal.md").read_text()
    assert not contract.ContractStatus.load(workspace).verdicts
    assert _accept(task_file, workspace) == 2
    queue.assert_called_once()


def test_accept_refuses_uncommitted_bytes_even_when_size_and_seconds_match(
    repo, task_file, tmp_path, monkeypatch
):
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


def test_a_timed_out_delivery_batch_yields_to_the_next_and_a_rejection_overrides_passes(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache"
    commit = "a" * 40
    items = ["tests/test_a.py", "tests/test_b.py"]
    tree = tmp_path / "tree"
    tree.mkdir()

    def record_file(file: str) -> None:
        test_driver._write(
            str(cache),
            dict(
                version=test_driver.RECORD_VERSION,
                commit=commit,
                clean=True,
                env_digest="0123456789abcdef",
                tests={f"{file}::test_ok": {"outcome": "passed"}},
                collected={file: ["test_ok"]},
            ),
        )

    batches = []

    def run_job(command: str, _tree: Path, timeout_s: float | None = None) -> tuple[int, str]:
        if "--environment" in command:
            return 0, "MV2FLOW_TEST_ENV 0123456789abcdef\n"
        batches.append(command)
        # The first batch runs out of time after one file; the next runs the rest.
        record_file(items[len(batches) - 1])
        return (124, "timed out after test_a\n") if len(batches) == 1 else (0, "ok\n")

    args = dict(
        cache_dir=cache,
        out=tmp_path / "selections",
        tree_at=lambda _: contextlib.nullcontext(tree),
        python="/venv/bin/python",
    )
    results, ran_jobs, code, _ = test_jobs.record_at(commit, items, run_job=run_job, **args)
    assert (ran_jobs, code) == (2, 0)
    assert test_results.head_results(results, items).verdict == "CLEAN"

    # A scheduler rejection is not erased by results the cache already holds.
    def rejected(command, _tree, timeout_s=None):
        if "--environment" in command:
            return 0, "MV2FLOW_TEST_ENV 0123456789abcdef\n"
        return 217, "mixed_checkout"

    cache_items = ["tests/test_a.py", "tests/test_c.py"]
    _, ran_jobs, code, _ = test_jobs.record_at(commit, cache_items, run_job=rejected, **args)
    assert (ran_jobs, code) == (1, 217)
