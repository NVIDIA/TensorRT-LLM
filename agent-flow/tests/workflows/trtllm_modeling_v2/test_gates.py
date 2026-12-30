# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Modeling-v2 gates behavior and regression checks."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from agent_flow.workflows.trtllm_modeling_v2.checks import acceptance as acceptance_checks
from agent_flow.workflows.trtllm_modeling_v2.checks import (
    check_config,
    delivery,
    gate_cli,
    pytest_node,
    test_results,
)
from agent_flow.workflows.trtllm_modeling_v2.checks import serve as sg
from agent_flow.workflows.trtllm_modeling_v2.checks import test_results as tc
from agent_flow.workflows.trtllm_modeling_v2.checks.delivery import Check as DeliveryCheck
from agent_flow.workflows.trtllm_modeling_v2.checks.delivery import DeliveryReport
from agent_flow.workflows.trtllm_modeling_v2.checks.harness import serve_driver, workload_io
from agent_flow.workflows.trtllm_modeling_v2.checks.harness import test_driver as drv
from agent_flow.workflows.trtllm_modeling_v2.infra.compute.commands import CommandResult
from agent_flow.workflows.trtllm_modeling_v2.infra.compute.environment import (
    RunEnvironment,
    resolve_environment,
)
from agent_flow.workflows.trtllm_modeling_v2.infra.git import CommitPolicy
from agent_flow.workflows.trtllm_modeling_v2.operators import coverage as catalog_paths
from agent_flow.workflows.trtllm_modeling_v2.run.validation import test_jobs
from agent_flow.workflows.trtllm_modeling_v2.run.validation.check_runner import CheckRunner
from agent_flow.workflows.trtllm_modeling_v2.run.validation.completion import (
    target_test_modules_check as target_tests,
)
from agent_flow.workflows.trtllm_modeling_v2.run.validation.completion import (
    tests_check as delivered_tests,
)

from ._helpers import _ENTRY, _REPO_ROOT, TARGET_REL, _build_repo, _verify, _write_entry

_gates_TASK = {
    "checkpoint_path": "/ckpt/Qwen3-30B-A3B",
    "parallel": "tp1",
    "trtllm_repo_path": "/repo",
    "accuracy": {
        "reference_yaml": "tests/integration/defs/accuracy/references/gsm8k.yaml",
    },
}


def _gates_env(world_size: int = 1, devices=(0,)):
    return resolve_environment(
        {"environment": {"kind": "local", "python": "/opt/venv/bin/python", "env": {}}},
        devices=devices,
        world_size=world_size,
    )


def _gates_recorder(result: CommandResult | list[CommandResult]):
    """A runner that returns canned results and records the commands it saw."""
    results = result if isinstance(result, list) else [result]
    seen: list[str] = []

    def run(command, env=None, timeout=0):
        seen.append(command)
        return results[min(len(seen) - 1, len(results) - 1)]

    run.seen = seen  # type: ignore[attr-defined]
    return run


def test_a_cancelled_gate_has_no_verdict_and_is_not_queued_again_at_once(tmp_path):
    """A gate job cancelled through the spool raises: missing, not FAIL, and no re-run here."""
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute.environment import RunEnvironment
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute.executor import CANCELLED
    from agent_flow.workflows.trtllm_modeling_v2.run.validation import check_runner
    from agent_flow.workflows.trtllm_modeling_v2.run.workflow import TrtllmModelingV2Workflow

    workflow = TrtllmModelingV2Workflow(workspace=tmp_path / "ws")
    workflow.environment = RunEnvironment(kind="local", python="python3", world_size=1)
    workflow.task_data = dict(_gates_TASK, trtllm_repo_path=str(tmp_path))
    runner = check_runner.CheckRunner(workflow)
    runner._await_session = lambda log: pytest.fail("a cancelled gate waits for no session")
    cancelled = f"{CANCELLED}: cancelled before it started"
    runs = []

    def run():
        runs.append(1)
        return SimpleNamespace(
            name="accuracy[gsm8k]", member="dep4", passed=False, infrastructure=cancelled
        )

    with pytest.raises(check_runner._SessionLost, match="measured nothing"):
        runner._gate_until_verdict(run, None)
    assert runs == [1]


def test_serve_sends_each_boot_prompt_and_honors_explicit_overrides(tmp_path):
    boot = sg.BootSpec.from_mapping(
        {
            "max_tokens": 64,
            "prompts": [
                "plain",
                {"prompt": "mapped"},
                {"prompt": "compare", "images": ["a", "b"]},
            ],
        },
        "accuracy.boot",
    )
    task = {"checkpoint_path": "model", "trtllm_repo_path": str(tmp_path)}
    requests = sg.serve_requests(task, sg.ServeSpec(), boot)
    assert [r["body"].get("prompt") for r in requests] == ["plain", "mapped", None]
    assert [r["body"]["max_tokens"] for r in requests] == [64, 64, 64]
    assert requests[-1]["body"]["messages"][0]["content"] == [
        {"type": "text", "text": "compare"},
        *({"type": "image_url", "image_url": {"url": str(tmp_path / name)}} for name in ("a", "b")),
    ]
    custom = sg.serve_requests(task, sg.ServeSpec(prompt="override", max_tokens=7), boot)
    assert [r["body"].get("prompt") for r in custom] == ["override", None]
    assert all(r["body"]["max_tokens"] == 7 for r in custom)


def test_the_gate_reads_the_driver_and_names_the_member(tmp_path):
    options = tmp_path / "core.llm_api.yaml"
    options.write_text("kv_cache_config: {free_gpu_memory_fraction: 0.6}\n", encoding="utf-8")
    task = {
        "checkpoint_path": "/ckpt/model",
        "trtllm_repo_path": str(tmp_path / "repo"),
        "parallel": "unified",
        "members": ["tp1", "tp2", "tep2", "dep2", "tp4", "tep4", "dep4"],
        "features": ["mtp", "multimodal"],
        "accuracy": {
            "reference_yaml": "x.yaml",
            "llm_api_options": str(options),
            "max_seq_len": 9216,
            "max_batch_size": 128,
        },
    }
    answer = {"index": 0, "status": 200, "text": " Paris."}
    stdout = (
        f"{workload_io.RECORD_MARKER} {json.dumps(answer)}\n"
        f"{workload_io.RECORD_MARKER} {json.dumps({**answer, 'index': 1})}\n"
        f"{serve_driver.SERVER_MARKER} {json.dumps({'healthy': True, 'boot_s': 3.0})}\n"
    )
    block = {"kind": "local", "python": "/venv/bin/python", "env": {"HF_HUB_OFFLINE": "1"}}
    result = sg.run_serve_gate(
        resolve_environment({"environment": block}, devices=(), world_size=1),
        task_data=task,
        runner=lambda command, env=None, timeout=0: CommandResult(returncode=0, stdout=stdout),
        features=[],
        unit="core",
        member="tp1",
        workdir=tmp_path,
    )
    assert result.passed, result.detail
    assert result.summary().startswith("[PASS] serve@tp1: trtllm-serve healthy after 3.0s")


NODE = "tests/integration/defs/accuracy/test_disaggregated_multinode.py::TestStep5::test_dep4"


PASS = '<testsuite><testcase name="native_hop"/></testsuite>'


@pytest.mark.parametrize(
    "second,code,expected",
    [
        (PASS, 0, True),
        ("<testsuite><testcase><skipped/></testcase></testsuite>", 0, False),
        ("<testsuite><testcase><failure/></testcase></testsuite>", 0, False),
        (None, 0, False),
        ("<broken", 0, False),
        (PASS, 7, False),
    ],
)
def test_every_node_must_have_a_fresh_successful_report(tmp_path, second, code, expected):
    work = tmp_path / "gate"
    work.mkdir()
    paths = [work / f"disagg.disagg.dep4.run.node{rank}.xml" for rank in range(2)]
    for path in paths:
        path.write_text(PASS)

    def runner(command, env, timeout):
        assert all(not path.exists() for path in paths), "stale reports must be removed"
        paths[0].write_text(PASS)
        if second is not None:
            paths[1].write_text(second)
        return CommandResult(returncode=code)

    result = pytest_node.run_node(
        RunEnvironment(kind="session_spool", python="python3"),
        name="disagg",
        node=NODE,
        task_data={"trtllm_repo_path": str(tmp_path)},
        workdir=work,
        timeout=60,
        runner=runner,
        nodes=2,
        unit="disagg",
        member="dep4",
    )
    assert result.passed == expected
    if expected:
        assert "node0" in result.detail and "node1" in result.detail


def test_nonzero_single_node_exit_cannot_pass_from_a_successful_xml(tmp_path):
    def runner(command, env, timeout):
        (tmp_path / "disagg.disagg.dep4.run.xml").write_text(PASS)
        return CommandResult(returncode=9)

    result = pytest_node.run_node(
        RunEnvironment(kind="local", python="python3"),
        name="disagg",
        node=NODE,
        task_data={"trtllm_repo_path": str(tmp_path)},
        workdir=tmp_path,
        timeout=60,
        runner=runner,
        unit="disagg",
        member="dep4",
    )
    assert not result.passed and "exited 9" in result.detail


def _cli_task(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(exist_ok=True)
    data = {
        "checkpoint_path": str(ckpt),
        "trtllm_repo_path": str(repo),
        "arch": "sm_100",
        "parallel": "unified",
        "members": ["tp2", "tep2"],
        "features": ["mtp", "disagg"],
        "environment": {"kind": "local", "python": "/usr/bin/python3"},
        "accuracy": {
            "reference_yaml": "r.yaml",
            "model_key": "M",
        },
        "verification": {
            "disagg": {
                "e2e": {"pytest": DISAGG_TEST, "env": {"LLM_MODELS_ROOT": "/models"}},
            },
        },
    }
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


DISAGG_TEST = (
    "tests/integration/defs/accuracy/test_disaggregated_serving.py::TestM::test_auto_dtype"
)


def _records(*texts):
    return "".join(
        f"{workload_io.RECORD_MARKER} {json.dumps({'index': n, 'text': t})}\n"
        for n, t in enumerate(texts)
    )


@pytest.fixture
def shell(monkeypatch):
    """Replace the executor-backed runner with a recorder answering `output`."""
    state = {"output": _records("Paris", "the process"), "seen": [], "junit": None}

    def fake_runner_for(executor, **kwargs):
        def run(command, env=None, timeout=0):
            state["seen"].append(command)
            report = re.search(r"--junitxml=([^\s']+)", command)
            if report and state["junit"] is not None:
                Path(report.group(1)).write_text(state["junit"], encoding="utf-8")
            output = state["output"]
            return CommandResult(
                returncode=0, stdout=output.pop(0) if isinstance(output, list) else output
            )

        return run

    monkeypatch.setattr(gate_cli, "shell_runner_for", fake_runner_for)
    return state


def test_an_uncommitted_target_fails_even_though_the_file_is_there(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "seed").write_text("s\n", encoding="utf-8")
    git("add", "seed")
    git("-c", "user.email=t@e.st", "-c", "user.name=t", "commit", "-qm", "seed")
    (tmp_path / "modeling.py").write_text("# never committed\n", encoding="utf-8")

    [check] = delivery.check_tree_committed(tmp_path, ("modeling.py",))
    assert not check.passed
    assert "a clone would not have them" in check.detail and "modeling.py" in check.detail


def test_an_op_imported_from_another_target_is_refused_and_copying_it_is_the_fix(tmp_path):
    [check] = delivery.check_model_ops(tmp_path, "models/family/mine", [("theirs", "norm", "rms")])
    assert not check.passed
    assert "another target's ops/ (theirs)" in check.detail
    assert "copy it into this target's ops/norm/" in check.detail


def test_the_ci_accuracy_test_is_the_generated_e2e_test_and_test_db_is_read_by_path(tmp_path):
    accuracy_test = delivery.accuracy_test_path(tmp_path, "gpt_oss", "pkg/models/gpt_oss/t")
    assert accuracy_test == "modeling_v2/gpt_oss/t/test_e2e.py"
    package = tmp_path / delivery.ACCURACY_TESTS_DIR / "modeling_v2" / "gpt_oss" / "t"
    package.mkdir(parents=True)
    (package / "test_e2e.py").write_text("class TestT:\n    def test_e2e(self, case): pass\n")
    (package / "e2e_cases.yaml").write_text("cases: [{id: one}]\n")
    db = tmp_path / delivery.TEST_DB_DIR
    db.mkdir(parents=True)
    (db / "l0_x.yml").write_text(
        "  - accuracy/modeling_v2/gpt_oss/other/test_e2e.py::TestOther::test_e2e\n",
        encoding="utf-8",
    )
    checks = {c.name: c.passed for c in delivery.check_test_registration(tmp_path, accuracy_test)}
    assert checks == {"tests:accuracy-file": True, "tests:test-db": False}
    (db / "l0_x.yml").write_text(
        f"  - accuracy/{accuracy_test}::TestT::test_e2e[one]\n", encoding="utf-8"
    )
    checks = {c.name: c.passed for c in delivery.check_test_registration(tmp_path, accuracy_test)}
    assert checks == {"tests:accuracy-file": True, "tests:test-db": True}
    # An entry may name the target's directory instead of the file; an entry that only shares
    # a string prefix with the path does not count.
    (db / "l0_x.yml").write_text(
        "  - accuracy/modeling_v2/gpt_oss/t TIMEOUT (30)\n", encoding="utf-8"
    )
    checks = {c.name: c.passed for c in delivery.check_test_registration(tmp_path, accuracy_test)}
    assert checks == {"tests:accuracy-file": True, "tests:test-db": True}
    (db / "l0_x.yml").write_text("  - accuracy/modeling_v2/gpt\n", encoding="utf-8")
    checks = {c.name: c.passed for c in delivery.check_test_registration(tmp_path, accuracy_test)}
    assert checks == {"tests:accuracy-file": True, "tests:test-db": False}
    # A list that names the test but is not valid YAML is one CI cannot read: no registration.
    (db / "l0_x.yml").write_text(
        f"l0_x:\n- condition: [\n  tests:\n  - accuracy/{accuracy_test}::TestT::test_e2e[one]\n",
        encoding="utf-8",
    )
    broken = {c.name: c for c in delivery.check_test_registration(tmp_path, accuracy_test)}
    assert not broken["tests:test-db"].passed
    assert "l0_x.yml" in broken["tests:test-db"].detail
    assert "not valid YAML" in broken["tests:test-db"].detail
    # A malformed list that does not name the test says nothing about its registration.
    (db / "l0_x.yml").write_text(
        f"  - accuracy/{accuracy_test}::TestT::test_e2e[one]\n", encoding="utf-8"
    )
    (db / "l0_y.yml").write_text("l0_y:\n- condition: [\n", encoding="utf-8")
    checks = {c.name: c.passed for c in delivery.check_test_registration(tmp_path, accuracy_test)}
    assert checks == {"tests:accuracy-file": True, "tests:test-db": True}


def test_a_run_that_writes_no_e2e_test_registers_each_e2e_pytest_test_instead(tmp_path):
    node = "tests/integration/defs/accuracy/test_m.py::TestM::test_long[tep4]"
    nodes = {"core": (node, node.replace("tep4", "dep4"))}
    absent = {c.name: c for c in delivery.check_ci_test_registration(tmp_path, nodes)}
    assert not absent["tests:accuracy-file"].passed
    assert (
        absent["tests:accuracy-file"].detail == "missing: tests/integration/defs/accuracy/test_m.py"
    )
    assert (
        not absent["tests:test-db"].passed
        and "CI would never run it" in absent["tests:test-db"].detail
    )
    test_file = tmp_path / "tests/integration/defs/accuracy/test_m.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("class TestM:\n    def test_long(self): pass\n")
    db = tmp_path / delivery.TEST_DB_DIR
    db.mkdir(parents=True)

    def listed(entry: str, wanted=nodes) -> dict[str, bool]:
        (db / "l0_x.yml").write_text(
            yaml.safe_dump({"version": "0.0.1", "l0_x": [{"tests": [entry]}]}), encoding="utf-8"
        )
        return {c.name: c.passed for c in delivery.check_ci_test_registration(tmp_path, wanted)}

    # Another test of the file does not select it; the node, its test, class, file or directory does.
    assert listed("accuracy/test_m.py::TestM::test_short") == {
        "tests:accuracy-file": True,
        "tests:test-db": False,
    }
    for entry in (
        "accuracy/test_m.py::TestM::test_long[dep4] TIMEOUT (90)",
        "accuracy/test_m.py::TestM::test_long",
        "accuracy/test_m.py::TestM",
        "accuracy/test_m.py",
        "accuracy",
    ):
        assert listed(entry) == {"tests:accuracy-file": True, "tests:test-db": True}, entry
    # A unit test is named from its own root; a node under neither root cannot be listed.
    unit = {"core": ("tests/unittest/_torch/test_u.py::test_u",)}
    (tmp_path / "tests/unittest/_torch").mkdir(parents=True)
    (tmp_path / "tests/unittest/_torch/test_u.py").write_text("def test_u(): pass\n")
    assert listed("unittest/_torch/test_u.py", unit)["tests:test-db"]
    # QA lists require exact/leaf test selectors for accuracy nodes and never select unit tests.
    (db / "l0_x.yml").unlink()
    qa_txt = tmp_path / delivery.QA_LISTS_DIR / "functional" / "llm_function_core.txt"
    qa_txt.parent.mkdir(parents=True)
    for bad_qa in (
        "accuracy/test_m.py",
        "accuracy/test_m.py::TestM",
        "accuracy/test_m.py::TestM::test_long",
    ):
        qa_txt.write_text(f"{bad_qa} TIMEOUT (90)\n", encoding="utf-8")
        res = {c.name: c.passed for c in delivery.check_ci_test_registration(tmp_path, nodes)}
        assert res == {"tests:accuracy-file": True, "tests:test-db": False}, bad_qa
    qa_txt.write_text(
        "accuracy/test_m.py::TestM::test_long[tep4] TIMEOUT (90)\n"
        "unittest/_torch/test_u.py::test_u\n",
        encoding="utf-8",
    )
    assert {c.name: c.passed for c in delivery.check_ci_test_registration(tmp_path, nodes)} == {
        "tests:accuracy-file": True,
        "tests:test-db": True,
    }
    whole_file = {"core": ("tests/integration/defs/accuracy/test_m.py",)}
    assert {
        c.name: c.passed for c in delivery.check_ci_test_registration(tmp_path, whole_file)
    } == {
        "tests:accuracy-file": True,
        "tests:test-db": True,
    }
    assert {c.name: c.passed for c in delivery.check_ci_test_registration(tmp_path, unit)} == {
        "tests:accuracy-file": True,
        "tests:test-db": False,
    }
    elsewhere = {"core": ("tests/x/test_a.py::TestA::test_long",)}
    [_, unnamed] = delivery.check_ci_test_registration(tmp_path, elsewhere)
    assert not unnamed.passed and "no test-db list can name it" in unnamed.detail
    # No e2e test written and none run instead: the target has no CI test.
    [nothing] = delivery.check_ci_test_registration(tmp_path, {})
    assert nothing.name == "tests:accuracy-file" and not nothing.passed
    assert "the target has no CI test" in nothing.detail


def test_e2e_registration_rejects_whole_file_past_two_cases_and_reports_stages(tmp_path):
    accuracy_test = "modeling_v2/qwen/qwen3__sm_103__default/test_e2e.py"
    test_file = tmp_path / delivery.ACCURACY_TESTS_DIR / accuracy_test
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        "class TestQ:\n    def test_e2e(self, case):\n        pass\n",
        encoding="utf-8",
    )
    (test_file.parent / "e2e_cases.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "model_dir": "${LLM_MODELS_ROOT}/m",
                "cases": [{"id": f"c{i}"} for i in range(4)],
            }
        ),
        encoding="utf-8",
    )
    db = tmp_path / delivery.TEST_DB_DIR
    db.mkdir(parents=True)

    def _write_db(blocks):
        # Use the real repository `{version, <context>: [...]}` top-level mapping structure.
        (db / "l0_gb300.yml").write_text(
            yaml.safe_dump({"version": "0.0.1", "l0_gb300": blocks}, sort_keys=False),
            encoding="utf-8",
        )

    # Whole-file, class-only, and method-only registrations are all rejected when > 2 cases.
    for unscoped in (
        f"accuracy/{accuracy_test}",
        f"accuracy/{accuracy_test}::TestQ",
        f"accuracy/{accuracy_test}::TestQ::test_e2e",
    ):
        _write_db([{"condition": {"terms": {"stage": "pre_merge"}}, "tests": [unscoped]}])
        failed = {c.name: c for c in delivery.check_test_registration(tmp_path, accuracy_test)}
        assert not failed["tests:test-db"].passed
        assert unscoped in failed["tests:test-db"].detail

    # Nonexistent case ID or wrong class name is rejected.
    _write_db(
        [
            {
                "condition": {"terms": {"stage": "pre_merge"}},
                "tests": [f"accuracy/{accuracy_test}::TestQ::test_e2e[typo]"],
            }
        ]
    )
    typo = {c.name: c for c in delivery.check_test_registration(tmp_path, accuracy_test)}
    assert not typo["tests:test-db"].passed
    assert "unknown case id 'typo'" in typo["tests:test-db"].detail

    # Individual valid case IDs tiered across pre_merge and post_merge pass and report stages.
    _write_db(
        [
            {
                "condition": {"terms": {"stage": "pre_merge"}},
                "tests": [f"accuracy/{accuracy_test}::TestQ::test_e2e[c0] TIMEOUT (60)"],
            },
            {
                "condition": {"terms": {"stage": "post_merge"}},
                "tests": [
                    f"accuracy/{accuracy_test}::TestQ::test_e2e[c1]",
                    f"accuracy/{accuracy_test}::TestQ::test_e2e[c2]",
                ],
            },
        ]
    )
    passed = {c.name: c for c in delivery.check_test_registration(tmp_path, accuracy_test)}
    assert passed["tests:test-db"].passed
    assert "pre_merge: 1" in passed["tests:test-db"].detail
    assert "post_merge: 2" in passed["tests:test-db"].detail

    # Corrupt e2e_cases.yaml fails explicitly rather than falling back to 0 cases.
    (test_file.parent / "e2e_cases.yaml").write_text(":::bad_yaml: [", encoding="utf-8")
    corrupt = {c.name: c for c in delivery.check_test_registration(tmp_path, accuracy_test)}
    assert not corrupt["tests:test-db"].passed
    assert "cannot read" in corrupt["tests:test-db"].detail


def test_delivery_accuracy_reference_handles_omitted_yaml_and_per_unit_keys(tmp_path):
    refs = tmp_path / delivery.ACCURACY_REFERENCES_DIR
    refs.mkdir(parents=True)
    (refs / "gsm8k.yaml").write_text(
        yaml.safe_dump(
            {
                "org/base": [{"accuracy": 85.0}],
                "org/mtp": [{"spec_dec_algo": "MTP", "accuracy": 84.5}],
            }
        ),
        encoding="utf-8",
    )
    # Omitted reference_yaml with task_data=None defaults to references/gsm8k.yaml (no TypeError).
    direct = delivery.check_accuracy_reference(tmp_path, None, "org/base")
    assert len(direct) == 1 and direct[0].passed

    # With task_data, per-unit model_key and omitted reference_yaml validate every unit row.
    task_data = {
        "trtllm_repo_path": str(tmp_path),
        "checkpoint_path": str(tmp_path / "ckpt"),
        "arch": "sm_103",
        "parallel": "tp1",
        "features": ["mtp"],
        "accuracy": {"model_key": {"core": "org/base", "mtp": "org/mtp"}},
    }
    res = delivery.check_accuracy_reference(
        tmp_path, None, "org/base", task_data=task_data, world_size=1
    )
    assert len(res) == 1 and res[0].passed
    assert "core:gsm8k" in res[0].detail and "mtp:gsm8k" in res[0].detail

    pytest_only = {
        **task_data,
        "features": [],
        "verification": {
            "core": {"e2e": {"pytest": "test_model.py::test_score", "members": ["tp1"]}}
        },
    }
    (report,) = delivery.check_accuracy_reference(tmp_path, None, "org/base", task_data=pytest_only)
    assert report.render().startswith("[waived] accuracy:reference")
    assert "pytest" in report.waived
    pytest_only["accuracy"] = {"model_key": "org/base", "reference_yaml": str(refs / "gsm8k.yaml")}
    (declared,) = delivery.check_accuracy_reference(
        tmp_path, None, "org/base", task_data=pytest_only
    )
    assert declared.passed and "core:gsm8k" in declared.detail and not declared.waived
    pytest_only["accuracy"]["model_key"] = "org/missing"
    (missing_row,) = delivery.check_accuracy_reference(
        tmp_path, None, "org/base", task_data=pytest_only
    )
    assert not missing_row.passed and "org/missing" in missing_row.detail

    # Missing MTP row fails delivery accuracy:reference check.
    (refs / "gsm8k.yaml").write_text(yaml.safe_dump({"org/base": [{"accuracy": 85.0}]}))
    missing = delivery.check_accuracy_reference(
        tmp_path, None, "org/base", task_data=task_data, world_size=1
    )
    assert len(missing) == 1 and not missing[0].passed
    assert "mtp:gsm8k" in missing[0].detail


@pytest.mark.skipif(
    not (_REPO_ROOT / "jenkins/scripts/cbts/cbts/rules/modeling_v2_source.py").is_file()
    or not (_REPO_ROOT / catalog_paths.MODELING_V2_PACKAGE / "models").is_dir(),
    reason="not running inside a full TensorRT-LLM checkout with CBTS rules present",
)
def test_delivery_routing_helpers_match_cbts_source_rules() -> None:
    """``delivery._routed_targets`` and ``_family_registered`` stay in step with CBTS."""
    cbts_path = _REPO_ROOT / "jenkins/scripts/cbts/cbts/rules/modeling_v2_source.py"
    spec = importlib.util.spec_from_file_location("_cbts_modeling_v2_source", cbts_path)
    assert spec is not None and spec.loader is not None
    cbts_source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cbts_source)

    models_dir = _REPO_ROOT / catalog_paths.MODELING_V2_PACKAGE / "models"
    models_pkg = f"{catalog_paths.MODELING_V2_PACKAGE.replace('/', '.')}.models"
    registry = models_dir / "__init__.py"
    registry_tree = ast.parse(registry.read_text(encoding="utf-8"))
    cbts_top_level: set[str] = set()
    for node in registry_tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names, _ = cbts_source.imported_names(node, models_pkg)
            cbts_top_level.update(names)

    routing_files = sorted(models_dir.glob("*/routing.py"))
    assert routing_files
    for routing in routing_files:
        tree = ast.parse(routing.read_text(encoding="utf-8"))
        assert delivery._routed_targets(tree) == (cbts_source.routed_targets(tree) or set()), (
            routing.parent.name
        )
        registered, _ = delivery._family_registered(registry, routing.parent.name, _REPO_ROOT)
        assert registered == (f"{models_pkg}.{routing.parent.name}.routing" in cbts_top_level), (
            routing.parent.name
        )


@pytest.mark.skipif(
    not (_REPO_ROOT / catalog_paths.MODELING_V2_PACKAGE).is_dir(),
    reason="not running inside a TensorRT-LLM checkout with modeling_v2 present",
)
@pytest.mark.parametrize(
    ("target_rel", "family", "model_key", "accuracy_test"),
    [
        (
            f"{catalog_paths.MODELING_V2_PACKAGE}/models/gpt_oss/gpt_oss_120b__sm_10x__default",
            "gpt_oss",
            "openai/gpt-oss-120b",
            "modeling_v2/gpt_oss/gpt_oss_120b__sm_10x__default/test_accuracy.py",
        ),
        (
            f"{catalog_paths.MODELING_V2_PACKAGE}/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default",
            "deepseek_v3",
            "deepseek-ai/DeepSeek-R1-0528",
            "modeling_v2/deepseek_v3/r1_0528_nvfp4__sm_10x__default/test_accuracy.py",
        ),
    ],
    ids=["gpt_oss", "deepseek_v3"],
)
def test_the_real_merged_target_layout_and_collected_tests(
    target_rel, family, model_key, accuracy_test
):
    """The path conventions must match what the repository actually uses.

    The `deepseek_v3` case is multi-rank, so it also holds the convention for
    the `comm` entries' op-matrix tests.
    """
    report = delivery.verify_delivery(
        repo_root=_REPO_ROOT,
        target_rel=target_rel,
        family=family,
        reference_yaml=f"{delivery.ACCURACY_REFERENCES_DIR}/gsm8k.yaml",
        model_key=model_key,
        accuracy_test=accuracy_test,
    )
    # This existing entry has only a manually launched multi-node rank body on main;
    # delivery must not treat it as a collected pytest test. All other conventions hold.
    # The gap is owed when git finds no base and advisory when the branch leaves the
    # entry alone, so the check holds in a shallow clone and in a full one.
    gaps = [
        check
        for check in report.checks
        if not check.passed or check.waived == delivery.UNCHANGED_ENTRY_ADVISORY
    ]
    assert [check.name for check in gaps] == ["test:comm/mnnvl_allreduce"], report.render()
    assert "missing:" in gaps[0].detail


def test_lifecycle_layout_is_a_choice_and_family_sharing_is_allowed(tmp_path):
    target = tmp_path / "models" / "family" / "custom_target"
    sibling = target.parent / "sibling"
    target.mkdir(parents=True)
    sibling.mkdir()
    (sibling / "modeling.py").write_text("class Other: pass\n")
    (target / "modeling.py").write_text("from ..shared import Base\nclass Model(Base): pass\n")
    (target / "weights.py").write_text("from ..weights import load_weights\n")
    assert all(
        check.passed for check in delivery.check_target(tmp_path, "models/family/custom_target")
    )
    (target / "modeling.py").write_text("from ..sibling.modeling import Other\n")
    checks = delivery.check_target(tmp_path, "models/family/custom_target")
    assert [check.name for check in checks if not check.passed] == ["target:isolated"]


def test_inherited_weights_need_no_local_file_but_present_python_is_validated(tmp_path):
    root = _build_repo(tmp_path)
    target = root / TARGET_REL
    (target / "weights.py").unlink()
    assert _verify(root).passed
    (target / "weights.py").write_text("def broken(\n", encoding="utf-8")
    assert any("weights.py" in check.detail for check in _verify(root).failures)


@pytest.mark.parametrize("location", ["helper", "family", "catalog_reexport"])
@pytest.mark.parametrize("defect", ["cells", "archs", "test"])
def test_indirect_entries_must_have_contracts_and_collected_tests(tmp_path, location, defect):
    root = _build_repo(tmp_path, modeling="from .helpers import run as operation\n")
    target = root / TARGET_REL
    helpers = target / "helpers"
    helpers.mkdir()
    (helpers / "__init__.py").write_text("from .nested import run\n", encoding="utf-8")
    nested = helpers / "nested.py"
    if location == "helper":
        nested.write_text("from ..ops.moe.router import Entry as run\n", encoding="utf-8")
        entry = target / "ops/moe/router.py"
        test = (
            root / catalog_paths.model_ops_tests_dir(TARGET_REL) / "moe/test_modeling_v2_router.py"
        )
    elif location == "family":
        nested.write_text("from ...shared import run\n", encoding="utf-8")
        (target.parent / "shared.py").write_text(
            "from .ops.norm.shared import Entry as run\n", encoding="utf-8"
        )
        entry = target.parent / "ops/norm/shared.py"
        test = (
            root
            / catalog_paths.CATALOG_TESTS_DIR
            / "models/gpt_oss/norm/test_modeling_v2_shared.py"
        )
        _write_entry(entry, test)
    else:
        nested.write_text(
            "from tensorrt_llm._torch.modeling_v2.catalog.norm import exported as run\n",
            encoding="utf-8",
        )
        entry = root / catalog_paths.CATALOG_DIR / "norm/flashinfer_rmsnorm.py"
        (entry.parent / "__init__.py").write_text(
            "from .flashinfer_rmsnorm import Entry as exported\n", encoding="utf-8"
        )
        test = (
            root / catalog_paths.CATALOG_TESTS_DIR / "norm/test_modeling_v2_flashinfer_rmsnorm.py"
        )
    assert _verify(root).passed
    if defect == "test":
        test.unlink()
    else:
        marker = "    CELLS =" if defect == "cells" else "    ARCHS ="
        entry.write_text(
            "\n".join(line for line in _ENTRY.splitlines() if not line.startswith(marker)),
            encoding="utf-8",
        )
    report = _verify(root)
    if defect == "test" and location == "helper":
        # A target's own entry is reported, not owed, without a test named by it.
        assert report.passed
        [check] = [c for c in report.checks if c.name.endswith("/ops/moe/router")]
        assert check.waived == delivery.TARGET_LOCAL_TEST_ADVISORY and "missing:" in check.detail
        return
    failures = report.failures
    assert failures
    assert any(
        "missing:" in check.detail if defect == "test" else f"no {defect.upper()}" in check.detail
        for check in failures
    )


@pytest.mark.parametrize("absolute", [False, True])
def test_family_helper_cannot_hide_sibling_import(tmp_path, absolute):
    root = _build_repo(tmp_path, modeling="from ..shared import Other\n")
    target = root / TARGET_REL
    sibling = target.parent / "sibling"
    sibling.mkdir()
    (sibling / "modeling.py").write_text("class Other: pass\n", encoding="utf-8")
    module = (
        "tensorrt_llm._torch.modeling_v2.models.gpt_oss.sibling.modeling"
        if absolute
        else ".sibling.modeling"
    )
    (target.parent / "shared.py").write_text(f"from {module} import Other\n", encoding="utf-8")
    assert any(check.name == "target:isolated" for check in _verify(root).failures)


@pytest.mark.parametrize("problem", ["missing", "syntax", "missing_submodule"])
def test_reachable_helper_errors_are_reported(tmp_path, problem):
    root = _build_repo(tmp_path, modeling="from .helper import run\n")
    target = root / TARGET_REL
    if problem == "syntax":
        (target / "helper.py").write_text("def run(\n", encoding="utf-8")
    elif problem == "missing_submodule":
        (target / "helper").mkdir()
        (target / "helper/__init__.py").write_text("from . import absent\n", encoding="utf-8")
    assert any(check.name.startswith("dependency:") for check in _verify(root).failures)


def test_target_initializer_and_optional_weights_dependencies_are_checked(tmp_path):
    root = _build_repo(tmp_path, modeling="class Model: pass\n")
    target = root / TARGET_REL
    (target / "__init__.py").write_text("from .bootstrap import start\n", encoding="utf-8")
    (target / "bootstrap.py").write_text(
        "from .ops.moe.router import Entry as start\n", encoding="utf-8"
    )
    (target / "weights.py").write_text("from .loader import load\n", encoding="utf-8")
    (target / "loader.py").write_text(
        "from .ops.moe.router import Entry as load\n", encoding="utf-8"
    )
    test = root / catalog_paths.model_ops_tests_dir(TARGET_REL) / "moe/test_modeling_v2_router.py"
    test.unlink()
    report = _verify(root)
    assert report.passed
    [check] = [c for c in report.checks if c.name.endswith("/ops/moe/router")]
    assert check.waived and "router" in check.detail


_SNAPSHOTS = {
    "periodic_snapshot_interval": 2048,
    "additional_snapshot_offsets_from_start": [256, 512, 768],
}


_OPTIONS = {
    "kv_cache_config": {
        "free_gpu_memory_fraction": 0.6,
        "enable_block_reuse": True,
        "mamba_state_config": _SNAPSHOTS,
        "use_kv_cache_manager_v2": True,
    },
    "enable_chunked_prefill": True,
    "max_num_tokens": 8192,
    "cuda_graph_config": {"enable_padding": True, "max_batch_size": 128},
}


_RUNTIME = {
    "cuda_graph": True,
    "chunked_prefill": True,
    "overlap_scheduler": True,
    "kv_cache_reuse": True,
    "extra_flags": [
        "--max_seq_len=9216",
        "--max_batch_size=128",
        "--max_num_tokens=8192",
        "--kv_cache_fraction=0.6",
        "--mamba_ssm_cache_dtype=auto",
    ],
}


def _reuse_task(tmp_path: Path, **extra) -> dict:
    options = tmp_path / "core.llm_api.yaml"
    options.write_text(yaml.safe_dump(_OPTIONS), encoding="utf-8")
    task = {
        "checkpoint_path": "/ckpt/model",
        "parallel": "unified",
        "trtllm_repo_path": str(tmp_path / "repo"),
        "features": [],
        "runtime": {"default": dict(_RUNTIME)},
        "accuracy": {"llm_api_options": {"core": str(options)}},
    }
    task.update(extra)
    return task


def test_each_member_is_launched_and_scheduled_at_its_own_width(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute.environment import RunEnvironment
    from agent_flow.workflows.trtllm_modeling_v2.run.workflow import TrtllmModelingV2Workflow

    workflow = TrtllmModelingV2Workflow(workspace=tmp_path / "ws")
    workflow.environment = RunEnvironment(
        kind="session_spool", python="python3", world_size=4, spool=str(tmp_path / "spool")
    )
    workflow.task_data = {"trtllm_repo_path": str(tmp_path)}
    runner = CheckRunner(workflow)
    assert runner._member_env("tp1").world_size == 1
    assert "mpirun -n 2" in runner._member_env("tep2").command("python x.py")
    assert "mpirun" not in runner._member_env("tp1").command("python x.py")
    assert runner._member_runner("tp1") is runner._member_runner("tp1")
    runner._member_runner("tep2")
    one = runner._member_runner("tep2", "all")
    two = runner._member_runner("tep2", "all", nodes=2)
    assert one is not two
    assert two is runner._member_runner("tep2", "all", nodes=2)
    # Keep node count separate when the per-node width and queue class match.
    assert sorted(runner._member_runners) == [
        ("1", 0, 1),
        ("2", 0, 1),
        ("all", 0, 1),
        ("all", 0, 2),
    ]


def test_an_attention_dp_rank_serves_its_share_of_the_global_batch():
    options = {
        "max_batch_size": 128,
        "cuda_graph_config": {
            "max_batch_size": 128,
            "batch_sizes": [1, 2, 4, 8, 16, 24, 32, 64, 128],
        },
    }
    check_config.share_batch(options, "dep4")
    assert options["max_batch_size"] == 32
    assert options["cuda_graph_config"] == {
        "max_batch_size": 32,
        "batch_sizes": [1, 2, 4, 8, 16, 24, 32],
    }


class _Delivery:
    def __init__(self, tmp_path: Path, head: str = "c0ffee1234567890"):
        self.task_data = {"trtllm_repo_path": str(tmp_path)}
        self.workspace = tmp_path / "ws"
        self.preflight = SimpleNamespace(target_rel="pkg/models/fam/target")
        self.git = lambda repo, *args: head + "\n"


def test_delivery_runs_the_delivered_tests_at_head_and_holds_on_their_passing(
    tmp_path, monkeypatch
):
    report = DeliveryReport(
        checks=(
            DeliveryCheck("test:gemm/x", True, str(tmp_path / "tests/test_modeling_v2_x.py")),
            # An entry the branch leaves alone is reported, and its test is not run.
            DeliveryCheck(
                "test:gemm/y",
                True,
                str(tmp_path / "tests/test_modeling_v2_y.py"),
                waived=delivery.UNCHANGED_ENTRY_ADVISORY,
            ),
        )
    )
    test = "tests/test_modeling_v2_x.py"
    asked = {}

    def list_test_files(repo, head, paths):
        asked["paths"] = list(paths)
        return [test]

    results = test_results.Results("c0ffee1234567890", "env", collected={test: ["test_a"]})
    monkeypatch.setattr(test_results, "list_test_files", list_test_files)
    monkeypatch.setattr(test_results, "recorded", lambda cache, commit, env_digest="": results)
    stage = _Delivery(tmp_path)
    # Not run at HEAD yet: nothing to say before delivery runs it.
    assert delivered_tests(stage, report) is None
    assert asked["paths"][1:] == [test]
    jobs = []

    def record_at(commit, files, **job):
        jobs.append((commit, list(files)))
        results.tests[f"{test}::test_a"] = {"outcome": "passed"}
        return results, 1, 0, ""

    monkeypatch.setattr(test_jobs, "job_runner", lambda workflow, name: (None, None, "python"))
    monkeypatch.setattr(test_jobs, "record_at", record_at)
    check = delivered_tests(stage, report, run=True)
    assert check.passed and jobs == [("c0ffee1234567890", [test])]
    # The scheduler judges the actual checkout after pytest has populated the cache.
    monkeypatch.setattr(test_jobs, "record_at", lambda *a, **k: (results, 1, 217, "mixed_checkout"))
    rejected = delivered_tests(stage, report, run=True)
    assert not rejected.passed and "mixed_checkout" in rejected.detail
    heads = iter(["c0ffee1234567890", "a-new-head"])
    stage.git = lambda *args: next(heads)
    changed = delivered_tests(stage, report, run=True)
    assert not changed.passed and "HEAD changed" in changed.detail
    stage.git = lambda *args: "c0ffee1234567890"
    # One that fails at HEAD fails the cheap read too.
    results.tests[f"{test}::test_a"] = {"outcome": "failed", "message": "wrong"}
    check = delivered_tests(stage, report)
    assert not check.passed and check.detail.startswith("FAILING")


def test_delivery_counts_the_targets_test_modules_and_warns_past_twenty(tmp_path):
    """An onboarded target arrived with 35 test modules, past what a reviewer accepts."""
    target = f"{catalog_paths.MODELING_V2_PACKAGE}/models/fam/target"
    tests = tmp_path / catalog_paths.model_ops_tests_dir(target)
    (tests / "attention").mkdir(parents=True)
    (tests / "_helpers.py").write_text("x = 1\n")
    for n in range(20):
        (tests / "attention" / f"test_modeling_v2_op{n}.py").write_text("def test_a():\n    pass\n")
    check = target_tests(tmp_path, target)
    assert check.passed and check.detail.startswith("20 test module(s), 40 lines")
    assert "WARNING" not in check.detail
    (tests / "test_forward.py").write_text("def test_b():\n    pass\n")
    check = target_tests(tmp_path, target)
    assert check.passed, "the budget never blocks delivery"
    assert check.detail.startswith("21 test module(s)")
    assert "WARNING: more than the 20 a reviewer accepts" in check.detail
    assert target_tests(tmp_path, f"{catalog_paths.MODELING_V2_PACKAGE}/models/fam/other") is None


_requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")


@_requires_git
def test_a_family_entry_the_branch_leaves_alone_is_reported_not_owed(tmp_path):
    from ._helpers import _ENTRY_TEST
    from ._helpers import _git as git

    root = _build_repo(tmp_path, modeling="from ..ops.norm.shared import Entry\n")
    family = (root / TARGET_REL).parent
    entry = family / "ops/norm/shared.py"
    entry.parent.mkdir(parents=True)
    # A family entry already on the base branch, with no test of its own and no CELLS.
    entry.write_text(_ENTRY.replace("    CELLS =", "    _CELLS ="), encoding="utf-8")
    git(root, "init", "-q", "-b", "main")
    git(root, "add", ".")
    git(root, "commit", "-qsm", "base")
    git(root, "checkout", "-qb", "target")
    policy = CommitPolicy(base_ref="main")

    def owed(report):
        return sorted(c.name for c in report.failures)

    def waived(report):
        return {c.name for c in report.checks if c.waived == delivery.UNCHANGED_ENTRY_ADVISORY}

    def verify():
        return delivery.verify_delivery(
            repo_root=root,
            target_rel=TARGET_REL,
            family="gpt_oss",
            reference_yaml=f"{delivery.ACCURACY_REFERENCES_DIR}/gsm8k.yaml",
            model_key="openai/gpt-oss-120b",
            accuracy_test=delivery.accuracy_test_path(root, "gpt_oss", TARGET_REL),
            commit_policy=policy,
        )

    # Unchanged on the branch: reported with its gaps, not owed.
    report = verify()
    assert not [c for c in report.failures if "shared" in c.name], report.render()
    assert waived(report) == {"test:ops/norm/shared", f"entry:{entry.relative_to(root)}"}
    assert "missing:" in next(c.detail for c in report.checks if c.name == "test:ops/norm/shared")
    # Another entry's new test in the same category directory leaves this entry alone.
    start = git(root, "rev-parse", "HEAD")
    tests_dir = root / catalog_paths.model_ops_tests_dir(str((family / "x").relative_to(root)))
    sibling = tests_dir.parent / "ops/norm/test_modeling_v2_other.py"
    sibling.parent.mkdir(parents=True)
    sibling.write_text("def test_other(): ...\n", encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-qsm", "test another entry")
    assert "test:ops/norm/shared" in waived(verify())
    # Moving the entry's own test away is a change to it: its gap is owed.
    own_test = sibling.parent / "test_modeling_v2_shared.py"
    own_test.write_text(_ENTRY_TEST, encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-qsm", "the entry's test")
    git(root, "branch", "-qf", "main")
    git(root, "mv", str(own_test), str(tests_dir.parent / "test_modeling_v2_shared.py"))
    git(root, "commit", "-qsm", "move the entry's test")
    assert "test:ops/norm/shared" in owed(verify())
    git(root, "reset", "-q", "--hard", start)
    git(root, "branch", "-qf", "main", start)
    # Changed on the branch, committed or not, its gaps are owed again.
    entry.write_text(entry.read_text() + "\n# changed\n", encoding="utf-8")
    assert {"test:ops/norm/shared", f"entry:{entry.relative_to(root)}"} <= set(owed(verify()))
    git(root, "commit", "-qsam", "change the family entry")
    assert "test:ops/norm/shared" in owed(verify())
    # With no base to compare with, nothing is excused.
    policy = CommitPolicy(base_ref="no-such-base")
    git(root, "branch", "-q", "-D", "main")
    for ref in delivery.DEFAULT_BASE_REFS:
        assert git(root, "branch", "--list", ref) == ""
    assert "test:ops/norm/shared" in owed(verify())


def _git(repo: Path, *args: str, env: dict | None = None) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **(env or {})},
    )
    return done.stdout.strip()


def _run(command: str) -> tuple[int, str]:
    # pytest-timeout is not a test dependency here.
    done = subprocess.run(
        command.replace(" --timeout=180", ""), shell=True, capture_output=True, text=True
    )
    return done.returncode, done.stdout + done.stderr


def test_a_failed_environment_probe_returns_no_results(tmp_path):
    results, jobs, code, tail = test_jobs.record_at(
        "c0ffee1234567890",
        ["tests/test_a.py"],
        cache_dir=tmp_path / "cache",
        out=tmp_path / "failed-probe",
        tree_at=lambda commit: contextlib.nullcontext(tmp_path),
        run_job=lambda command, tree, timeout_s=None: (1, "unavailable"),
        python=sys.executable,
    )
    assert not results.env_digest and results.unrun(["tests/test_a.py"])
    assert jobs == 0 and code == 1 and "environment probe failed" in tail


@_requires_git
def test_a_module_that_skips_itself_on_import_has_a_result_not_a_hole(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_other_arch.py").write_text(
        "import pytest\n\npytest.skip('certified on sm_100 only', allow_module_level=True)\n\n\n"
        "def test_never():\n    assert False\n",
        encoding="utf-8",
    )
    (repo / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    head = _git(repo, "rev-parse", "HEAD")
    cache = tmp_path / "ws" / tc.CACHE_DIRNAME
    code, _ = _run(
        f"{sys.executable} {drv.__file__} run --cache {cache} --repo {repo} "
        "tests/test_other_arch.py -- -q -p no:cacheprovider"
    )
    assert code == 0
    results = tc.recorded(cache, head)
    assert results.unrun(["tests/test_other_arch.py"]) == []
    skip = results.result("tests/test_other_arch.py")
    assert skip.outcome == "skipped" and "sm_100 only" in skip.message


def test_a_unit_that_drafts_with_an_earlier_units_drafter_is_held_to_its_floor():
    resolve = acceptance_checks.resolve_acceptance_floor_spec
    accuracy = {"acceptance": {"mtp": {"min_absolute": 1.5}}}
    # `multimodal` comes after `mtp` and runs its drafter: mtp's floor holds it.
    assert resolve(accuracy, "multimodal", ["mtp", "multimodal"]).value == 1.5
    assert resolve(accuracy, "multimodal", ["multimodal"]) is None
    accuracy["acceptance"]["multimodal"] = {"max_tokens": 128}
    assert resolve(accuracy, "multimodal", ["mtp", "multimodal"]).value == 1.5
    accuracy["acceptance"]["multimodal"] = 1.8
    assert resolve(accuracy, "multimodal", ["mtp", "multimodal"]).value == 1.8
    accuracy["acceptance"]["multimodal"] = {"measured_reference": 2.0}
    assert resolve(accuracy, "multimodal", ["mtp", "multimodal"]).value == pytest.approx(1.9)


def test_acceptance_uses_the_most_specific_prompt_source():
    resolve = acceptance_checks.resolve_acceptance_workload
    block = {"prompts": ["shared"], "default": {"dataset": "local/data"}, "mtp": {"num_prompts": 2}}
    workload = resolve({"acceptance": block}, "mtp")
    assert not workload.prompts and workload.dataset is not None
    assert workload.dataset["source"] == "local/data" and workload.dataset["num"] == 2
    block["mtp"] = {"prompts": ["custom"]}
    assert resolve({"acceptance": block}, "mtp").prompts == ("custom",)


_LAYOUT_PACKAGE = "tensorrt_llm/_torch/modeling_v2"
_LAYOUT_TESTS = "tests/unittest/_torch/modeling_v2"
_LAYOUT_TARGET = f"{_LAYOUT_PACKAGE}/models/layout_family/layout_target"
_SHARED_MOE_ENTRIES = (
    "fp4_block_scale_moe_runner",
    "mxe4m3_mxe2m1_block_scale_moe_runner",
    "noaux_tc_op",
)


@pytest.mark.parametrize("layout", ["moe/ops", "moe"])
def test_shared_moe_test_layout_paths_and_delivery(tmp_path: Path, layout: str) -> None:
    name = "fp4_block_scale_moe_runner"
    source = f"{_LAYOUT_PACKAGE}/catalog/moe/{name}.py"
    test = f"{_LAYOUT_TESTS}/{layout}/test_modeling_v2_{name}.py"
    _write_entry(tmp_path / source, tmp_path / test)
    model = tmp_path / _LAYOUT_TARGET / "modeling.py"
    model.parent.mkdir(parents=True)
    model.write_text(
        f"from tensorrt_llm._torch.modeling_v2.catalog.moe.{name} import Entry\n",
        encoding="utf-8",
    )

    assert catalog_paths.shared_entry_paths(f"moe/{name}", tmp_path) == (source, test)
    assert catalog_paths.is_entry_file(test, f"moe/{name}")
    [check] = delivery.check_catalog_tests(tmp_path, [("moe", name)])
    assert check.passed, check.detail
    assert check.detail == str(tmp_path / test)
    checks = delivery._dependency_checks(tmp_path, _LAYOUT_TARGET)
    assert checks and all(c.passed for c in checks), checks
    assert any(c.detail == str(tmp_path / test) for c in checks)


def test_shared_moe_mixed_layout_resolves_each_entry_separately(tmp_path: Path) -> None:
    expected: dict[str, str] = {}
    for index, name in enumerate(_SHARED_MOE_ENTRIES):
        layout = "moe" if index == 1 else "moe/ops"
        test = f"{_LAYOUT_TESTS}/{layout}/test_modeling_v2_{name}.py"
        source = f"{_LAYOUT_PACKAGE}/catalog/moe/{name}.py"
        _write_entry(tmp_path / source, tmp_path / test)
        expected[name] = test
    duplicate = tmp_path / _LAYOUT_TESTS / f"moe/test_modeling_v2_{_SHARED_MOE_ENTRIES[0]}.py"
    duplicate.write_text("def test_without_cells() -> None:\n    pass\n", encoding="utf-8")

    for name, test in expected.items():
        assert catalog_paths.shared_entry_paths(f"moe/{name}", tmp_path)[1] == test
        [check] = delivery.check_catalog_tests(tmp_path, [("moe", name)])
        assert check.passed and check.detail == str(tmp_path / test), check
    other_source = f"{_LAYOUT_PACKAGE}/catalog/gemm/dense.py"
    other_test = f"{_LAYOUT_TESTS}/gemm/test_modeling_v2_dense.py"
    _write_entry(tmp_path / other_source, tmp_path / other_test)
    assert catalog_paths.shared_entry_paths("gemm/dense", tmp_path) == (other_source, other_test)
    assert delivery.check_catalog_tests(tmp_path, [("gemm", "dense")])[0].passed


@pytest.mark.parametrize("owner", ["family", "target"])
@pytest.mark.parametrize("category", ["moe", "comm"])
@pytest.mark.parametrize("mirrored", [False, True], ids=["category_dir", "ops_dir"])
def test_model_op_test_layout_preserves_owner_and_category(
    tmp_path: Path, owner: str, category: str, mirrored: bool
) -> None:
    owner_tail = "models/layout_family" + ("/layout_target" if owner == "target" else "")
    owner_rel = f"{_LAYOUT_PACKAGE}/{owner_tail}"
    source = f"{owner_rel}/ops/{category}/probe.py"
    component = f"ops/{category}" if mirrored else category
    test = f"{_LAYOUT_TESTS}/{owner_tail}/{component}/test_modeling_v2_probe.py"
    _write_entry(tmp_path / source, tmp_path / test)
    model = tmp_path / _LAYOUT_TARGET / "modeling.py"
    model.parent.mkdir(parents=True, exist_ok=True)
    relative_import = "." if owner == "target" else ".."
    model.write_text(f"from {relative_import}ops.{category}.probe import Entry\n", encoding="utf-8")
    item = catalog_paths.QueueItem(n=1, mode="verify", target=f"ops/{category}/probe")

    assert catalog_paths.model_ops_tests_dir(owner_rel) == f"{_LAYOUT_TESTS}/{owner_tail}"
    assert catalog_paths.entry_paths(item, owner_rel, tmp_path) == (source, test)
    assert catalog_paths.is_entry_file(test, item.target)
    [check] = delivery.check_model_op_tests(
        tmp_path, owner_rel, [(Path(owner_rel).name, category, "probe")]
    )
    assert check.passed and check.detail == str(tmp_path / test), check
    checks = delivery._dependency_checks(tmp_path, _LAYOUT_TARGET)
    assert checks and all(c.passed for c in checks), checks
    assert any(c.detail == str(tmp_path / test) for c in checks)


def test_family_cache_manager_and_operator_contracts_are_checked_independently(tmp_path):
    family = (tmp_path / _LAYOUT_TARGET).parent
    cache = family / "ops/cache/cache_manager.py"
    cache.parent.mkdir(parents=True)
    model = tmp_path / _LAYOUT_TARGET / "modeling.py"
    model.parent.mkdir(parents=True)
    model.write_text("from ..ops.cache.cache_manager import Cache\n")
    manager = (
        "from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager "
        "import DSACacheManagerV2 as Base\nclass Cache(Base): pass\n"
    )
    cache.write_text(manager)
    assert all(c.passed for c in delivery._dependency_checks(tmp_path, _LAYOUT_TARGET))
    for source in (
        "class Helper: pass\ndef cache(x): return x\n",
        manager + "class Kernel(OpWrapper): pass\n",
    ):
        cache.write_text(source)
        failed = [c for c in delivery._dependency_checks(tmp_path, _LAYOUT_TARGET) if not c.passed]
        assert any(c.name.startswith("entry:") and "cache_manager" in c.name for c in failed)


@pytest.mark.parametrize("shared", [False, True], ids=["target", "shared"])
@pytest.mark.parametrize("mirrored", [False, True], ids=["category_dir", "ops_dir"])
def test_op_matrix_layout_retains_collected_launcher_and_rank_body(
    tmp_path: Path, shared: bool, mirrored: bool
) -> None:
    category = "moe" if shared else "comm"
    if shared:
        source = f"{_LAYOUT_PACKAGE}/catalog/moe/probe.py"
        tests = f"{_LAYOUT_TESTS}/moe" + ("/ops" if mirrored else "")
    else:
        source = f"{_LAYOUT_TARGET}/ops/comm/probe.py"
        tests = f"{_LAYOUT_TESTS}/models/layout_family/layout_target/"
        tests += "ops/comm" if mirrored else "comm"
    launcher = f"{tests}/test_modeling_v2_probe_op_matrix.py"
    rank_body = f"{tests}/_probe_op_matrix.py"
    _write_entry(tmp_path / source, tmp_path / rank_body)
    (tmp_path / launcher).write_text("def test_matrix() -> None:\n    pass\n", encoding="utf-8")

    if shared:
        paths = catalog_paths.shared_entry_paths("moe/probe", tmp_path)
        checks = delivery.check_catalog_tests(tmp_path, [(category, "probe")])
    else:
        item = catalog_paths.QueueItem(n=1, mode="verify", target="ops/comm/probe")
        paths = catalog_paths.entry_paths(item, _LAYOUT_TARGET, tmp_path)
        checks = delivery.check_model_op_tests(
            tmp_path, _LAYOUT_TARGET, [("layout_target", category, "probe")]
        )
    assert paths == (source, launcher, rank_body)
    assert len(checks) == 1 and checks[0].passed, checks
    assert checks[0].detail == str(tmp_path / launcher)
    assert catalog_paths.is_entry_file(launcher, f"{'moe' if shared else 'ops/comm'}/probe")
    assert catalog_paths.is_entry_file(rank_body, f"{'moe' if shared else 'ops/comm'}/probe")


@pytest.mark.parametrize("shared", [False, True], ids=["target", "shared"])
@pytest.mark.parametrize("defect", ["rank-body-only", "no-cells"])
def test_new_test_layout_does_not_accept_missing_or_unexercised_tests(
    tmp_path: Path, shared: bool, defect: str
) -> None:
    if shared:
        source = f"{_LAYOUT_PACKAGE}/catalog/moe/probe.py"
        tests = f"{_LAYOUT_TESTS}/moe/ops"
        imported = "tensorrt_llm._torch.modeling_v2.catalog.moe.probe"
    else:
        source = f"{_LAYOUT_TARGET}/ops/moe/probe.py"
        tests = f"{_LAYOUT_TESTS}/models/layout_family/layout_target/ops/moe"
        imported = ".ops.moe.probe"
    filename = "_probe_op_matrix.py" if defect == "rank-body-only" else "test_modeling_v2_probe.py"
    test = tmp_path / tests / filename
    _write_entry(tmp_path / source, test)
    if defect == "no-cells":
        test.write_text("def test_without_cells() -> None:\n    pass\n", encoding="utf-8")
    model = tmp_path / _LAYOUT_TARGET / "modeling.py"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text(f"from {imported} import Entry\n", encoding="utf-8")

    checks = (
        delivery.check_catalog_tests(tmp_path, [("moe", "probe")])
        if shared
        else delivery.check_model_op_tests(
            tmp_path, _LAYOUT_TARGET, [("layout_target", "moe", "probe")]
        )
    )
    expected = "missing:" if defect == "rank-body-only" else "never reads the entry's .CELLS"
    assert len(checks) == 1 and expected in checks[0].detail, checks
    assert checks[0].passed is not shared and bool(checks[0].waived) is not shared
    dependency = delivery._dependency_checks(tmp_path, _LAYOUT_TARGET)
    said = [check for check in dependency if expected in check.detail]
    assert len(said) == 1 and said[0].passed is not shared, said
    assert [check for check in dependency if not check.passed] == ([] if not shared else said)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (f"{_LAYOUT_TESTS}/moe/ops/test_modeling_v2_probe.py", True),
        (f"{_LAYOUT_TESTS}/moe/test_modeling_v2_probe.py", True),
        (f"{_LAYOUT_TESTS}/gemm/ops/test_modeling_v2_probe.py", False),
        (
            f"{_LAYOUT_TESTS}/models/layout_family/layout_target/ops/moe/test_modeling_v2_probe.py",
            False,
        ),
        (
            f"{_LAYOUT_TESTS}/models/layout_family/layout_target/moe/ops/test_modeling_v2_probe.py",
            False,
        ),
    ],
)
def test_shared_moe_entry_file_boundary(path: str, expected: bool) -> None:
    assert catalog_paths.is_entry_file(path, "moe/probe") is expected


@pytest.mark.parametrize("component", ["comm", "ops/comm"])
def test_new_model_op_uses_existing_component_directory(tmp_path: Path, component: str) -> None:
    tests = f"{_LAYOUT_TESTS}/models/layout_family/layout_target/{component}"
    existing = tmp_path / tests / "test_modeling_v2_existing_op_matrix.py"
    existing.parent.mkdir(parents=True)
    existing.write_text("def test_existing(): pass\n", encoding="utf-8")
    item = catalog_paths.QueueItem(n=1, mode="verify", target="ops/comm/new_collective")
    expected = f"{tests}/test_modeling_v2_new_collective.py"
    assert catalog_paths.entry_paths(item, _LAYOUT_TARGET, tmp_path)[1] == expected
    [check] = delivery.check_model_op_tests(
        tmp_path, _LAYOUT_TARGET, [("layout_target", "comm", "new_collective")]
    )
    assert check.passed and check.waived and check.detail == f"missing: {expected}"
    _write_entry(tmp_path / _LAYOUT_TARGET / "ops/comm/new_collective.py", tmp_path / expected)
    [check] = delivery.check_model_op_tests(
        tmp_path, _LAYOUT_TARGET, [("layout_target", "comm", "new_collective")]
    )
    assert check.passed and check.detail == str(tmp_path / expected)


@pytest.mark.parametrize("owner", ["shared", "family", "target"])
def test_new_moe_entry_uses_contract_directory(tmp_path: Path, owner: str) -> None:
    name = "new_probe"
    owner_rel = ""
    tests_base = _LAYOUT_TESTS
    if owner != "shared":
        owner_tail = "models/layout_family" + ("/layout_target" if owner == "target" else "")
        owner_rel = f"{_LAYOUT_PACKAGE}/{owner_tail}"
        tests_base = f"{_LAYOUT_TESTS}/{owner_tail}"
    old_dir = tmp_path / tests_base / "moe"
    old_dir.mkdir(parents=True)
    (old_dir / "test_modeling_v2_existing.py").write_text(
        "def test_existing(): pass\n", encoding="utf-8"
    )
    tests_dir = f"{tests_base}/ops/moe" if owner_rel else f"{tests_base}/moe/ops"
    expected = f"{tests_dir}/test_modeling_v2_{name}.py"

    if owner_rel:
        source = f"{owner_rel}/ops/moe/{name}.py"
        item = catalog_paths.QueueItem(n=1, mode="verify", target=f"ops/moe/{name}")
        paths = catalog_paths.entry_paths(item, owner_rel, tmp_path)
        [check] = delivery.check_model_op_tests(
            tmp_path, owner_rel, [(Path(owner_rel).name, "moe", name)]
        )
    else:
        source = f"{_LAYOUT_PACKAGE}/catalog/moe/{name}.py"
        paths = catalog_paths.shared_entry_paths(f"moe/{name}", tmp_path)
        [check] = delivery.check_catalog_tests(tmp_path, [("moe", name)])
    assert paths == (source, expected)
    assert check.detail == f"missing: {expected}"
    assert check.passed is (owner == "target") and bool(check.waived) is (owner == "target")

    _write_entry(tmp_path / source, tmp_path / expected)
    if owner_rel:
        [check] = delivery.check_model_op_tests(
            tmp_path, owner_rel, [(Path(owner_rel).name, "moe", name)]
        )
    else:
        [check] = delivery.check_catalog_tests(tmp_path, [("moe", name)])
    assert check.passed and check.detail == str(tmp_path / expected)


def test_shared_moe_matrix_variant_keeps_launcher_and_rank_body(tmp_path: Path) -> None:
    tests = tmp_path / _LAYOUT_TESTS / "moe/ops"
    tests.mkdir(parents=True)
    for name in ("test_modeling_v2_probe_op_matrix.py", "_probe_op_matrix.py"):
        (tests / name).write_text("# Matrix entry.\n", encoding="utf-8")
    item = catalog_paths.queue_item_from_ref("verify:moe/probe@site", "matrix_probe")
    assert item is not None and item.variant is not None
    name = item.variant.rsplit("/", 1)[-1]
    target_tests = f"{_LAYOUT_TESTS}/models/layout_family/layout_target/ops/moe"
    (tmp_path / _LAYOUT_TESTS / "models/layout_family/layout_target/moe").mkdir(parents=True)
    assert catalog_paths.entry_paths(item, _LAYOUT_TARGET, tmp_path) == (
        f"{_LAYOUT_TARGET}/{item.variant}.py",
        f"{target_tests}/test_modeling_v2_{name}_op_matrix.py",
        f"{target_tests}/_{name}_op_matrix.py",
    )


def test_dflash_keeps_the_speculative_config_its_options_declare(tmp_path):
    task = _reuse_task(tmp_path, features=["dflash"])
    drafter = {"decoding_type": "DFlash", "max_draft_len": 3, "speculative_model": "/drafter"}
    Path(task["accuracy"]["llm_api_options"]["core"]).write_text(
        yaml.safe_dump({**_OPTIONS, "speculative_config": drafter}), encoding="utf-8"
    )
    config = check_config.check_configuration(
        task,
        RunEnvironment(kind="local", python="/py", world_size=1, env={}),
        unit="core",
        features=["dflash"],
        max_tokens=8,
        member="tp1",
    )
    # Before, a dflash unit fell through to `speculative_config: None`: the engine ran with
    # no drafter, and the acceptance gate measured nothing it asked for.
    assert config["llm"]["speculative_config"] == drafter
    assert check_config.speculation_flags(["dflash"], max_draft_len=3) == [
        "--spec_decode_algo=DFlash",
        "--spec_decode_max_draft_len=3",
    ]


def test_serve_driver_pins_single_frontend_for_single_process_tp1() -> None:
    spec = {"model": "/ckpt", "world_size": 1, "serve_args": ["--config", "cfg.yaml"]}
    argv = serve_driver.server_argv(spec, 8000, single_process=True)
    assert argv[-2:] == ["--num_serve_frontends", "1"]
    assert "--num_serve_frontends" not in serve_driver.server_argv(spec, 8000, single_process=False)

    for explicit in (["--num_serve_frontends=2"], ["--num_serve_frontends", "2"]):
        got = serve_driver.server_argv(
            {"model": "/ckpt", "world_size": 1, "serve_args": ["--config", "cfg.yaml", *explicit]},
            8000,
            single_process=True,
        )
        assert got[-len(explicit) :] == explicit
        assert sum(a.split("=", 1)[0] == "--num_serve_frontends" for a in got) == 1


def test_entry_contract_accepts_symbolic_archs_and_helper_built_cells(tmp_path: Path) -> None:
    symbolic = tmp_path / "symbolic_op.py"
    symbolic.write_text(
        "from ..archs import SERVED_ARCHS\n"
        "def _cell(m):\n    return Cell(why='m', spec={'m': m})\n"
        "class Op(OpWrapper):\n"
        "    ARCHS = SERVED_ARCHS\n"
        "    CELLS = tuple(_cell(m) for m in (1, 8))\n"
        "    def __call__(self): pass\n"
        "    def reference(self): pass\n",
        encoding="utf-8",
    )
    contract = delivery.entry_contract(symbolic)
    assert contract.problems == (), contract
    assert delivery._contract_detail(contract) == "Op: declared cells on declared archs"

    for name, body in (
        ("empty", "ARCHS = frozenset()\n    CELLS = ()"),
        ("inherited_empty", "ARCHS = OpWrapper.ARCHS\n    CELLS = OpWrapper.CELLS"),
        ("invalid_literals", "ARCHS = frozenset({'todo'})\n    CELLS = (1, None)"),
    ):
        bad = tmp_path / f"{name}_op.py"
        bad.write_text(
            "class Op(OpWrapper):\n"
            f"    {body}\n"
            "    def __call__(self): pass\n"
            "    def reference(self): pass\n",
            encoding="utf-8",
        )
        problems = delivery.entry_contract(bad).problems
        assert any("CELLS" in p for p in problems) and any("ARCHS" in p for p in problems), (
            name,
            problems,
        )


@pytest.mark.parametrize("size", [1, 2])
def test_small_e2e_registrations_validate_every_selector_component(
    tmp_path: Path, size: int
) -> None:
    target = "modeling_v2/family/target/test_e2e.py"
    file = tmp_path / delivery.ACCURACY_TESTS_DIR / target
    file.parent.mkdir(parents=True)
    file.write_text("class TestT:\n    def test_e2e(self, case): pass\n")
    db = tmp_path / delivery.TEST_DB_DIR / "l0_test.yml"
    db.parent.mkdir(parents=True)
    path = f"accuracy/{target}"
    db.write_text(f"- {path}::TestT::test_e2e[c0]\n")

    def registration():
        return next(
            c
            for c in delivery.check_test_registration(tmp_path, target)
            if c.name == "tests:test-db"
        )

    assert "missing case manifest" in registration().detail and not registration().passed
    file.with_name("e2e_cases.yaml").write_text(
        yaml.safe_dump({"cases": [{"id": f"c{i}"} for i in range(size)]})
    )
    assert registration().passed
    for selector in (
        f"{path}::TestT::wrong[c0]",
        f"{path}::Other::test_e2e[c0]",
        f"{path}::TestT::test_e2e[absent]",
        f"{path}::TestT::test_e2e",
        f"{Path(path).parent}::TestT::test_e2e[c0]",
    ):
        db.write_text(f"- {selector}\n")
        result = registration()
        assert not result.passed and selector in result.detail


def test_the_serve_driver_names_the_tree_its_server_imported(tmp_path, monkeypatch, capsys):
    """A passing serve gate names the tree the server imported.

    The server writes its own log and the gate reads the driver's output. Without the driver
    repeating the import hooks' lines, the gate named no tree and accept refused it ("it
    imported no commit it named").
    """
    tree = tmp_path / "snapshot"
    resolve = f"[mv2flow-resolve] module=tensorrt_llm origin={tree}/tensorrt_llm/__init__.py\n"
    log = tmp_path / "server.log"

    class Server:
        returncode = 0

        def poll(self):
            return None

    def start(argv, path, env):
        path.write_text(f"boot\n{resolve}ready\n", encoding="utf-8")
        return Server()

    monkeypatch.setattr(serve_driver.runtime, "start_server", start)
    monkeypatch.setattr(serve_driver.runtime, "free_port", lambda: 8000)
    monkeypatch.setattr(serve_driver.runtime, "wait_healthy", lambda *a: 2.0)
    monkeypatch.setattr(serve_driver, "_holders", lambda world: set())
    monkeypatch.setattr(serve_driver, "stop", lambda *a: {"returncode": 0})
    monkeypatch.setattr(serve_driver, "ask", lambda *a: {"index": 0, "status": 200, "text": "ok"})
    serve_driver.run({"model": "/ckpt", "server_log": str(log), "requests": [{"id": "a"}]})
    out = capsys.readouterr().out
    assert resolve in out and out.index(resolve) < out.index(serve_driver.SERVER_MARKER)
    from agent_flow.workflows.trtllm_modeling_v2.run.workspace.snapshots import CheckTree

    pin = CheckTree("1" * 40, tree)
    assert pin.observe(out) and pin.imported() == ("1" * 40,)


def test_default_boot_image_is_scoped_to_multimodal_unit_and_its_variants():
    from agent_flow.workflows.trtllm_modeling_v2.checks import boot

    task = {
        "features": ["multimodal", "dflash"],
        "variants": {"mm_fp8": {"unit": "multimodal", "kv_cache_dtype": "fp8"}},
    }
    mm = boot.resolve_boot_spec(task, unit="multimodal", features=["multimodal"])
    mm_var = boot.resolve_boot_spec(task, unit="mm_fp8", features=["multimodal"])
    dflash = boot.resolve_boot_spec(task, unit="dflash", features=["multimodal", "dflash"])
    assert mm.has_images and mm_var.has_images
    assert not dflash.has_images
    task["accuracy"] = {
        "boot": {"dflash": {"prompts": [{"prompt": "caption", "images": ["explicit.png"]}]}}
    }
    custom = boot.resolve_boot_spec(task, unit="dflash", features=task["features"])
    assert [item.images for item in custom.items] == [("explicit.png",)]


def test_check_routing_rejects_comments_undecorated_and_unregistered_families(
    tmp_path: Path,
) -> None:
    models = tmp_path / catalog_paths.MODELING_V2_PACKAGE / "models"
    family = models / "demo"
    target_rel = f"{catalog_paths.MODELING_V2_PACKAGE}/models/demo/tgt"
    (family / "tgt").mkdir(parents=True)
    routing = family / "routing.py"
    registry = models / "__init__.py"

    # Comment-only reference fails routing:target and missing models/__init__.py fails routing:registry.
    routing.write_text("# from .tgt.modeling import Model\n", encoding="utf-8")
    checks = {c.name: c for c in delivery.check_routing(tmp_path, "demo", target_rel)}
    assert not checks["routing:target"].passed
    assert not checks["routing:registry"].passed

    # Undecorated routes, non-target returns, and unresolved returns fail routing:target.
    registry.write_text("from .demo import routing as demo_routing\n", encoding="utf-8")
    for bad_source in (
        "def route(*args):\n    from .tgt.modeling import Model\n    return Model\n",
        '@routes("DemoForCausalLM")\ndef route(*args):\n'
        "    from .tgt.modeling import Model\n    return None\n",
        '@routes("DemoForCausalLM")\ndef route(*args):\n'
        "    from .other.modeling import Model\n    return Model\n",
        '@routes("DemoForCausalLM")\ndef route(flag):\n'
        "    from .tgt.modeling import Model\n    if flag: return Model\n    return choose()\n",
    ):
        routing.write_text(bad_source, encoding="utf-8")
        checks = {c.name: c for c in delivery.check_routing(tmp_path, "demo", target_rel)}
        assert not checks["routing:target"].passed, bad_source
        assert checks["routing:registry"].passed, bad_source

    # Valid @routes function returning target class still fails when family is unregistered.
    routing.write_text(
        '@routes("DemoForCausalLM")\n'
        "def route(*args):\n"
        "    from .tgt.modeling import Model\n"
        "    return Model\n",
        encoding="utf-8",
    )
    for unregistered in (
        "",
        "# from .demo import routing",
        "from .other import routing",
        "from . import demo",
        "from .demo import csrc",
        "if False:\n    from .demo import routing",
        "def later():\n    from .demo import routing",
    ):
        registry.write_text(unregistered, encoding="utf-8")
        checks = {c.name: c for c in delivery.check_routing(tmp_path, "demo", target_rel)}
        assert checks["routing:target"].passed, unregistered
        assert not checks["routing:registry"].passed, unregistered

    # Accepted registration styles pass both checks.
    for registered in (
        "from .demo import routing as demo_routing\n",
        "from .demo.routing import route\n",
        f"import {catalog_paths.MODELING_V2_PACKAGE.replace('/', '.')}.models.demo.routing\n",
    ):
        registry.write_text(registered, encoding="utf-8")
        checks = {c.name: c for c in delivery.check_routing(tmp_path, "demo", target_rel)}
        assert checks["routing:target"].passed and checks["routing:registry"].passed, registered


def test_test_registration_honors_ignore_options_and_supports_qa_lists(tmp_path: Path) -> None:
    acc = "modeling_v2/a/b/test_accuracy.py"
    acc_file = tmp_path / delivery.ACCURACY_TESTS_DIR / acc
    acc_file.parent.mkdir(parents=True)
    acc_file.write_text("def test_acc(): pass\n", encoding="utf-8")
    db = tmp_path / delivery.TEST_DB_DIR
    db.mkdir(parents=True)

    # --ignore and --ignore-glob exclude the file from matching.
    for entry in (
        f"accuracy/modeling_v2/a --ignore=accuracy/{acc}",
        "accuracy/modeling_v2/a --ignore ./accuracy/modeling_v2/a/b",
        "accuracy/modeling_v2/a --ignore-glob='**/b'",
        "accuracy/modeling_v2/a --ignore-glob ./accuracy/**/b/*",
        "accuracy/modeling_v2/a --ignore=accuracy/modeling_v2/a/b",
        "accuracy/modeling_v2/a --ignore-glob=accuracy/modeling_v2/a/**/test_*.py",
    ):
        (db / "l0_x.yml").write_text(
            yaml.safe_dump({"version": "0.0.1", "l0_x": [{"tests": [entry]}]}),
            encoding="utf-8",
        )
        checks = {c.name: c.passed for c in delivery.check_test_registration(tmp_path, acc)}
        assert checks == {"tests:accuracy-file": True, "tests:test-db": False}, entry
        ci = {
            c.name: c.passed
            for c in delivery.check_ci_test_registration(
                tmp_path, {"core": (f"{delivery.ACCURACY_TESTS_DIR}/{acc}::test_acc",)}
            )
        }
        assert ci == {"tests:accuracy-file": True, "tests:test-db": False}, entry

    # Unrelated --ignore / --ignore-glob patterns keep the file eligible.
    for entry in (
        "accuracy/modeling_v2/a --ignore=accuracy/modeling_v2/a/b/test_acc",
        "accuracy/modeling_v2/a --ignore-glob=*/other/*",
    ):
        (db / "l0_x.yml").write_text(
            yaml.safe_dump({"version": "0.0.1", "l0_x": [{"tests": [entry]}]}),
            encoding="utf-8",
        )
        checks = {c.name: c.passed for c in delivery.check_test_registration(tmp_path, acc)}
        assert checks == {"tests:accuracy-file": True, "tests:test-db": True}, entry
        ci = {
            c.name: c.passed
            for c in delivery.check_ci_test_registration(
                tmp_path, {"core": (f"{delivery.ACCURACY_TESTS_DIR}/{acc}::test_acc",)}
            )
        }
        assert ci == {"tests:accuracy-file": True, "tests:test-db": True}, entry

    # Accuracy entries are matched as written; a leading ./ is rejected by --test-list.
    (db / "l0_x.yml").write_text(
        yaml.safe_dump({"version": "0.0.1", "l0_x": [{"tests": [f"./accuracy/{acc}::test_acc"]}]}),
        encoding="utf-8",
    )
    checks = {c.name: c.passed for c in delivery.check_test_registration(tmp_path, acc)}
    assert checks == {"tests:accuracy-file": True, "tests:test-db": False}

    for explicit in (f"accuracy/{acc}", "accuracy/modeling_v2/a/b"):
        entry = f"{explicit} --ignore={explicit}"
        assert delivery._entry_selector(entry, f"accuracy/{acc}") == explicit

    # QA .txt listing accepts a leaf test selector and rejects ./ spellings.
    (db / "l0_x.yml").unlink()
    qa_txt = tmp_path / delivery.QA_LISTS_DIR / "functional" / "llm_function_core.txt"
    qa_txt.parent.mkdir(parents=True)
    qa_txt.write_text(f"# sm107\n./accuracy/{acc}::test_acc | 01:00:00\n", encoding="utf-8")
    checks = {c.name: c for c in delivery.check_test_registration(tmp_path, acc)}
    assert not checks["tests:test-db"].passed

    qa_txt.write_text(f"# sm107\naccuracy/{acc}::test_acc | 01:00:00\n", encoding="utf-8")
    checks = {c.name: c for c in delivery.check_test_registration(tmp_path, acc)}
    assert checks["tests:test-db"].passed
    assert "qa/functional/llm_function_core.txt" in checks["tests:test-db"].detail

    # QA .yml listing (both tests:[{case:...}] and block formats) accepts leaf selectors and
    # rejects whole-file entries that --test-list cannot match.
    qa_txt.unlink()
    qa_yml = tmp_path / delivery.QA_LISTS_DIR / "functional" / "llm_function_multinode.yml"
    qa_yml.write_text(
        yaml.safe_dump({"tests": [{"case": f"accuracy/{acc}::test_acc"}]}),
        encoding="utf-8",
    )
    checks = {c.name: c for c in delivery.check_test_registration(tmp_path, acc)}
    assert checks["tests:test-db"].passed
    assert "qa/functional/llm_function_multinode.yml" in checks["tests:test-db"].detail

    qa_yml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "llm_perf_multinode": [
                    {"condition": {"clusters": ["GB300"]}, "tests": [f"accuracy/{acc} | 02:00:00"]}
                ],
            }
        ),
        encoding="utf-8",
    )
    checks = {c.name: c for c in delivery.check_test_registration(tmp_path, acc)}
    assert not checks["tests:test-db"].passed
    assert f"accuracy/{acc}" in checks["tests:test-db"].detail

    qa_yml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "llm_perf_multinode": [
                    {
                        "condition": {"clusters": ["GB300"]},
                        "tests": [f"accuracy/{acc}::test_acc | 02:00:00"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    checks = {c.name: c for c in delivery.check_test_registration(tmp_path, acc)}
    assert checks["tests:test-db"].passed

    # QA list selectors on generated test_e2e.py require exact test selectors (even <=2 cases)
    # and still validate manifest case IDs.
    e2e_rel = "modeling_v2/a/b/test_e2e.py"
    e2e_file = tmp_path / delivery.ACCURACY_TESTS_DIR / e2e_rel
    e2e_file.write_text("class TestB:\n    def test_e2e(self, case): pass\n", encoding="utf-8")
    (e2e_file.parent / "e2e_cases.yaml").write_text(
        "cases: [{id: c0}, {id: c1}]\n", encoding="utf-8"
    )
    qa_yml.unlink()
    qa_txt.write_text(f"accuracy/{e2e_rel} TIMEOUT (60)\n", encoding="utf-8")
    whole_qa = {c.name: c for c in delivery.check_test_registration(tmp_path, e2e_rel)}
    assert not whole_qa["tests:test-db"].passed
    assert f"accuracy/{e2e_rel}" in whole_qa["tests:test-db"].detail
    qa_txt.unlink()

    qa_yml.write_text(
        yaml.safe_dump({"tests": [{"case": f"accuracy/{e2e_rel}::TestB::test_e2e[bad]"}]}),
        encoding="utf-8",
    )
    bad = {c.name: c for c in delivery.check_test_registration(tmp_path, e2e_rel)}
    assert (
        not bad["tests:test-db"].passed and "unknown case id 'bad'" in bad["tests:test-db"].detail
    )
    qa_yml.write_text(
        yaml.safe_dump({"tests": [{"case": f"accuracy/{e2e_rel}::TestB::test_e2e[c0]"}]}),
        encoding="utf-8",
    )
    ok = {c.name: c for c in delivery.check_test_registration(tmp_path, e2e_rel)}
    assert ok["tests:test-db"].passed

    (e2e_file.parent / "e2e_cases.yaml").write_text("cases: [{id: c0}, {id: c1}, {id: c2}]\n")
    for selector in (f"accuracy/{e2e_rel}", f"accuracy/{e2e_rel}::Other::test_e2e[c0]"):
        qa_yml.write_text(yaml.safe_dump({"tests": [{"case": selector}]}))
        result = {c.name: c for c in delivery.check_test_registration(tmp_path, e2e_rel)}[
            "tests:test-db"
        ]
        assert not result.passed and selector in result.detail, selector
