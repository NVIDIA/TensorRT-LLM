# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Modeling-v2 graph behavior and regression checks."""

from __future__ import annotations

import json

import pytest
import yaml

from agent_flow.workflows.trtllm_modeling_v2.run import graph as g
from agent_flow.workflows.trtllm_modeling_v2.run.records.state import (
    STAGE_EXECUTION,
    WorkflowState,
    load_state,
    save_state,
)


def _t(tid, kind="kernel", deps=(), touches=(), gpus=1, minutes=60, goal=None, **kw):
    return g.Task(
        id=tid,
        kind=kind,
        goal=goal or f"do {tid}",
        depends_on=list(deps),
        touches=list(touches),
        gpus=gpus,
        est_minutes=minutes,
        **kw,
    )


def _graph(*tasks):
    return g.Graph(tasks=list(tasks))


def test_tasks_that_name_the_same_file_never_run_together():
    graph = _graph(
        _t("a", touches=["models/x/modeling.py"]),
        _t("b", touches=["models/x/", "./models/x/modeling.py"]),
        _t("c", touches=["models/x/weights.py"]),
    )
    assert [t.id for t in g.next_to_start(graph, free_gpus=8)] == ["a", "c"]
    graph.tasks[0].status = "running"
    assert [t.id for t in g.next_to_start(graph, free_gpus=8)] == ["c"]
    graph.tasks[0].status = "done"
    assert [t.id for t in g.next_to_start(graph, free_gpus=8)] == ["b", "c"]


def test_an_investigation_never_gates_a_check_and_a_check_never_gates_a_kernel():
    probe = g.Task(id="probe", kind="investigate", goal="find out why")
    extra = g.Task(id="extra", kind="feature", goal="nice", priority="nice_to_have")
    gate = g.Task(id="gate", kind="check", goal="run", satisfies=["core:boot@tp1"])
    core = g.Task(id="core", kind="assemble", goal="core", satisfies=["core:boot@tp1"],
                  depends_on=["probe", "extra"])  # fmt: skip
    kernel = g.Task(id="k1", kind="kernel", goal="entry", depends_on=["gate"])
    errors = g.validate(g.Graph(tasks=[probe, extra, gate, core, kernel]))
    assert any("'core': depends on 'probe', an `investigate` task" in e for e in errors)
    assert any("'core': depends on 'extra', a nice_to_have task" in e for e in errors)
    assert any("'k1': depends on 'gate', a `check` task" in e for e in errors)
    core.depends_on, kernel.depends_on = [], []
    assert not [
        e
        for e in g.validate(g.Graph(tasks=[probe, extra, gate, core, kernel]))
        if "informs" in e or "never waits" in e
    ]


def test_strict_proposal_load_and_kernel_ref_validation_catch_schema_mistakes(tmp_path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        yaml.safe_dump({"tasks": [{"id": "c", "kind": "assemble", "goal": "g", "deps": ["k"]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown key"):
        g.Graph.load(bad_yaml, strict=True)

    bad_ref = g.Task(id="k1", kind="kernel", goal="op", ref="core")
    bad_short = g.Task(id="k2", kind="kernel", goal="op", ref="onboard:core")
    good_row = g.Task(id="k3", kind="kernel", goal="op", ref="1")
    good_shared = g.Task(id="k4", kind="kernel", goal="op", ref="onboard:gemm/draft_head@proj")
    good_local = g.Task(id="k5", kind="kernel", goal="op", ref="verify:ops/moe/latent")
    errs = g.validate(
        g.Graph(tasks=[bad_ref, bad_short, good_row, good_shared, good_local]),
    )
    assert len(errs) == 2
    assert any("'k1': kernel ref 'core'" in e for e in errs)
    assert any("'k2': kernel ref 'onboard:core'" in e for e in errs)


def test_revision_cannot_reassign_live_workers_or_bypass_file_ownership():
    active = _t("live", kind="assemble", status="running", touches=["models/a.py"])
    active.satisfies = ["core:boot@tp1"]
    stale = _t("live", kind="assemble", touches=["models/b.py"], gpus=0)
    stale.satisfies = ["core:e2e@tp1"]
    other = _t("other", kind="feature", touches=["models/a.py"])
    adopted, errors = g.apply_revision(_graph(active), _graph(stale, other), "replan")
    assert not errors and not g.next_to_start(adopted, free_gpus=2)
    assert adopted.by_id()["live"].satisfies == ["core:boot@tp1"]
    other.touches = ["models/../elsewhere/file.py"]
    assert g.validate(_graph(other), allowed_paths=["models/"])


def test_round_trip_preserves_every_field_and_an_unknown_version_is_rejected(tmp_path):
    path = tmp_path / "state.json"
    original = WorkflowState(
        task_path="/x/task.yaml",
        stage=STAGE_EXECUTION,
        done=False,
        slug="qwen3-30b-a3b-sm_103-tp1",
        branch="trtllm-modeling-v2/qwen3-30b-a3b-sm_103-tp1",
        devices=[2, 3],
    )
    save_state(path, original)
    assert load_state(path) == original
    path.write_text(json.dumps({"version": 1, "task_path": "t", "stage": "plan"}))
    with pytest.raises(ValueError, match="Unsupported checkpoint version"):
        load_state(path)
