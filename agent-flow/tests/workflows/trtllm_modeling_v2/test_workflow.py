# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Modeling-v2 workflow behavior and regression checks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from agent_flow.workflows.trtllm_modeling_v2.infra.compute.commands import CommandResult

from ._helpers import (
    TARGET_REL,
    Script,
    _install,
    _state,
    _workflow,
    _write_vocabulary,
    unit_tasks,
    write_graph,
)


def test_the_feature_skill_names_only_paths_the_tree_has():
    """The skill and the workers' reuse rule are maps of paths: a path the tree lost is stale."""
    from agent_flow.workflows.trtllm_modeling_v2.agents.prompts import _common, worker
    from agent_flow.workflows.trtllm_modeling_v2.agents.roles import PACKAGED_SKILLS_DIR

    root = Path(__file__).resolve().parents[4]
    if not (root / "tensorrt_llm").is_dir():
        pytest.skip("not inside a TensorRT-LLM checkout")
    skill = PACKAGED_SKILLS_DIR / "trtllm-modeling-v2-features"
    text = "\n".join(
        [
            *(p.read_text() for p in skill.rglob("*.md")),
            Path(worker.__file__).read_text(),
            Path(_common.__file__).read_text(),
            *(p.read_text() for p in Path(_common.__file__).parent.rglob("*.j2")),
        ]
    )
    named = set()
    for found in re.findall(r"`((?:_torch|tensorrt_llm|tests|cpp|examples)/[^`\s]+)`", text):
        path = found.split("::")[0].rstrip(".,;:)")
        path = "tensorrt_llm/" + path if path.startswith("_torch/") else path
        if not any(ch in path for ch in "*<{["):
            named.add(path)
    missing = sorted(p for p in named if not (root / p).exists())
    assert not missing, f"the feature skill names paths this tree lacks: {missing}"


def test_preflight_failure_ends_the_run_before_any_agent(tmp_path, task_file, monkeypatch):
    def broken(argv, env=None, timeout=0):
        return CommandResult(returncode=0, stdout="0, 20000, 183359, 99, 10.3\n")

    workflow = _workflow(tmp_path, command_runner=broken)
    calls = _install(monkeypatch, workflow, Script(None))
    workflow.run(task_file)
    assert calls == []
    assert "preflight failed" in (tmp_path / "ws" / "journal.md").read_text()


@pytest.mark.parametrize("survey", [False, True], ids=["direct-assembly", "survey-then-kernel"])
def test_only_the_planner_dispatches_workers(tmp_path, task_file, monkeypatch, survey):
    wf = _workflow(tmp_path, event_window_s=0)
    ws = wf.workspace
    best = {"sha": "feed123", "cells": 1, "ref": "previous-best", "at": 1} if survey else None
    legacy = json.dumps({"cells": {"retired@tp4": {"sha": "feed123"}}, "best": best})
    if best:
        (ws / "cells.json").write_text(legacy)
        (ws / "coverage.yaml").write_text("retired: []\n")
    point_branch = Mock(wraps=wf._point_branch)
    monkeypatch.setattr(wf, "_point_branch", point_branch)
    survey_task = {"id": "survey", "kind": "survey", "goal": "Check which entries can be reused"}

    def planner(turn, prompt):
        assert "Contract keys for satisfies: core:e2e@tp1" in prompt
        if turn == 1 and survey:
            write_graph(prompt, [survey_task])
        elif turn == 2 and survey:
            assert "2 proposed kernel row(s)" in prompt
            write_graph(
                prompt,
                [
                    survey_task,
                    {
                        "id": "certify-norm",
                        "kind": "kernel",
                        "ref": "core",
                        "goal": "Certify the new geometry",
                    },
                ],
            )
        elif turn == 3 and survey:
            assert "kernel ref 'core'" in prompt
            write_graph(
                prompt,
                [
                    survey_task,
                    {
                        "id": "certify-norm",
                        "kind": "kernel",
                        "ref": "onboard:ops/norm/chosen",
                        "goal": "Implement norm",
                        "touches": [f"{TARGET_REL}/ops_norm_chosen.py"],
                    },
                ],
            )
        elif turn == 1 + 3 * int(survey):
            tasks = unit_tasks(ws)
            if survey:
                assert f"writes {TARGET_REL}/ops/norm/chosen.py" in prompt
                tasks[0]["depends_on"] = ["certify-norm"]
                tasks += [
                    survey_task,
                    {
                        "id": "certify-norm",
                        "kind": "kernel",
                        "ref": "2",
                        "goal": "Certify the new geometry",
                        "touches": [f"{TARGET_REL}/ops/norm/chosen.py"],
                        "depends_on": ["survey"],
                    },
                ]
            write_graph(prompt, tasks)
        else:
            return {"decision": "DONE", "summary": "check the contract"}
        return {"decision": "GRAPH_UPDATED", "summary": "plan required work"}

    def surveyor(turn, prompt):
        assert str(wf.task_data["trtllm_repo_path"]) in prompt
        for removed in ("surface.md", "prior_art.md", "tree_map.md", "Surface survey"):
            assert removed not in prompt
        _write_vocabulary(
            ws,
            [
                {"n": 1, "mode": "onboard", "target": "ops/norm/alternative"},
                {"n": 2, "mode": "onboard", "target": "ops/norm/chosen"},
            ],
        )
        return {"decision": "DRAFT_READY", "summary": "two candidates"}

    calls = _install(monkeypatch, wf, Script(None, planner=planner, surveyor=surveyor))
    wf.run(task_file)
    assert _state(tmp_path).verdict == "delivered"
    for removed in ("surface.md", "prior_art.md", "tree_map.md"):
        assert not (ws / removed).exists()
    report = json.loads((ws / "metrics.json").read_text())
    assert report["cells"] == {
        "states": {"core@tp1": "holding"},
        "holding": ["core@tp1"],
        "best": best,
    }
    assert report["uncovered_features"] == []
    assert {call.args[0] for call in point_branch.call_args_list} == {"bringup", "correct"}
    assert report["milestones"]["bringup"]["sha"] == "c0ffee1"
    journal = (ws / "journal.md").read_text()
    assert "cells (latest required checks): core@tp1: holding" in journal
    if best:
        assert (ws / "cells.json").read_text() == legacy
        assert (ws / "coverage.yaml").read_text() == "retired: []\n"
        assert "historical best: `feed123` (branch `previous-best`)" in journal
    else:
        assert not (ws / "cells.json").exists() and not (ws / "coverage.yaml").exists()
        assert "historical best:" not in journal
    assert calls[0][0] == "planner"
    assert sum(role == "surveyor" for role, _ in calls) == int(survey)
    kernels = [text for role, text in calls if role == "kernel_writer"]
    assert len(kernels) == int(survey)
    if survey:
        assert "ops/norm/chosen" in kernels[0]
    else:
        assert not (ws / "vocabulary.yaml").exists()
    tasks = yaml.safe_load((ws / "graph.yaml").read_text())["tasks"]
    assert {t["id"] for t in tasks} == ({"survey", "certify-norm", "core"} if survey else {"core"})
