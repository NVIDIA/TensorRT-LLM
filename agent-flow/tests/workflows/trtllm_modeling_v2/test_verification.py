# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run's tests (``verification``): the flow's, changed by the spec, and the spec's own.

Schema, contract, preflight, the generated e2e test and how each kind of test runs.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from agent_flow.workflows.trtllm_modeling_v2.checks import accuracy as accuracy_checks
from agent_flow.workflows.trtllm_modeling_v2.checks import check_config, e2e, user_tests
from agent_flow.workflows.trtllm_modeling_v2.infra.compute.commands import CommandResult
from agent_flow.workflows.trtllm_modeling_v2.infra.compute.environment import RunEnvironment
from agent_flow.workflows.trtllm_modeling_v2.infra.git import CommitPolicy, audit_commits
from agent_flow.workflows.trtllm_modeling_v2.run.startup import preflight
from agent_flow.workflows.trtllm_modeling_v2.run.validation import contract as contract_mod
from agent_flow.workflows.trtllm_modeling_v2.run.validation.check_runner import CheckRunner
from agent_flow.workflows.trtllm_modeling_v2.spec import task_schema
from agent_flow.workflows.trtllm_modeling_v2.spec import verification as verification_mod

from ._helpers import e2e_answer, model_core_records

LONG = "tests/x/test_a.py::TestA::test_long[{member}]"
SPARSE = "sparse_topk_exceeded"
ROUTING = "tests/x/test_b.py"
PASS = '<testsuite><testcase classname="TestA" name="test_long"/></testsuite>'
FAMILY = "qwen3"
TARGET = "tensorrt_llm/_torch/modeling_v2/models/qwen3/qwen3_8b__sm_103__unified"


def _spec(tmp_path, tests=None, **extra) -> dict:
    checkpoint, repo = tmp_path / "models" / "Qwen3-8B", tmp_path / "repo"
    checkpoint.mkdir(parents=True, exist_ok=True)
    repo.mkdir(exist_ok=True)
    spec = {
        "checkpoint_path": str(checkpoint),
        "arch": "sm_103",
        "parallel": "unified",
        "members": ["tep4", "dep4"],
        "trtllm_repo_path": str(repo),
        "environment": {
            "kind": "local",
            "python": "/usr/bin/python3",
            "env": {
                "TRTLLM_MODELING_V2": "require",
                "TMPDIR": "/scratch/tmp",
                "LLM_MODELS_ROOT": str(tmp_path / "models"),
            },
        },
        "accuracy": {
            "model_key": "Qwen/Qwen3-8B",
        },
    }
    if tests is not None:
        spec["verification"] = tests
    spec.update(extra)
    return spec


def _load(tmp_path, spec) -> dict:
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return task_schema.load_and_validate_task_yaml(path)


def _tests():
    return {
        "core": {
            "long_ctx": {
                "purpose": "a 32k-token prompt is answered as at 1k",
                "pytest": LONG,
                "members": "all",
                "stage": "delivery",
            },
            "routing": {
                "purpose": "the router picks the reference's experts",
                "pytest": ROUTING,
                "devices": 2,
            },
        }
    }


def _contract(data) -> dict[str, contract_mod.Check]:
    return {c.key: c for c in contract_mod.compile_contract(data, world_size=4).checks}


# ----------------------------------------------------------------------------- the contract


def test_the_flow_derives_its_tests_and_the_spec_adds_its_own(tmp_path):
    data = _load(tmp_path, _spec(tmp_path, _tests()))
    contract = contract_mod.compile_contract(data, world_size=4)
    checks = {c.key: c for c in contract.checks}
    # The flow's own: one e2e test per member, its boot prompts and benchmark on one engine.
    for member in ("tep4", "dep4"):
        e2e_check = checks[f"core:e2e@{member}"]
        assert e2e_check.stage == contract_mod.STAGE_LANDING and e2e_check.scores
        assert e2e_check.origin == verification_mod.ORIGIN_FLOW
        assert e2e_check.runner == verification_mod.RUN_DATASETS
    # The spec's own: a whole-model test at every member at its stage, a module test once.
    assert checks["core:long_ctx@tep4"].stage == contract_mod.STAGE_DELIVERY
    assert checks["core:long_ctx@dep4"].origin == verification_mod.ORIGIN_SPEC
    assert checks["core:routing@tp2"].stage == contract_mod.STAGE_LANDING
    assert {c.key for c in contract.by_stage(contract_mod.STAGE_DELIVERY)} >= {
        "core:long_ctx@tep4",
        "core:long_ctx@dep4",
    }
    assert any("`long_ctx`, the spec's own" in note for note in contract.notes)
    assert "| from |" in contract.render() and "| spec |" in contract.render()
    assert all(c.inputs for c in contract.checks)
    tests = {(t.feature, t.name): t for t in contract_mod.run_tests(data, world_size=4)}
    assert tests[("core", "e2e")].datasets == ("generate", "gsm8k")


@pytest.mark.parametrize(
    "name",
    [
        "MV2FLOW_E2E_REFERENCES",
        "MV2FLOW_E2E_CUSTOM",
        "INTEGRATION_TEST",
        "TRTLLM_ACCURACY_NO_REFERENCE",
    ],
)
def test_spec_refuses_test_env_that_controls_scoring(tmp_path, name):
    spec = _spec(tmp_path, {"core": {"e2e": {"env": {name: "1"}}}})
    with pytest.raises(task_schema.TaskSchemaError, match=rf"core\.e2e\.env\.{name}.*controlled"):
        _load(tmp_path, spec)


def test_an_entry_named_like_a_flow_test_changes_it_and_enabled_false_drops_it(tmp_path):
    default = _contract(_load(tmp_path, _spec(tmp_path)))
    tests = {"core": {"e2e": {"datasets": ["generate", "gsm8k", "mmlu"], "stage": "delivery"}}}
    changed = _contract(_load(tmp_path, _spec(tmp_path, tests)))
    check = changed["core:e2e@tep4"]
    assert check.stage == contract_mod.STAGE_DELIVERY
    assert check.origin == verification_mod.ORIGIN_CHANGED
    # What the test runs is part of what its check reads: the change runs it again.
    assert check.inputs != default["core:e2e@tep4"].inputs
    # Brought by a test of the tree instead, the e2e check runs that test.
    tests = {"core": {"e2e": {"pytest": LONG}}}
    swapped = _contract(_load(tmp_path, _spec(tmp_path, tests)))["core:e2e@tep4"]
    assert swapped.runner == verification_mod.RUN_PYTEST and not swapped.scores
    # Turned off, it is not owed.
    off = _contract(_load(tmp_path, _spec(tmp_path, {"core": {"e2e": {"enabled": False}}})))
    assert not any(key.startswith("core:e2e") for key in off)


def test_a_run_whose_e2e_runs_pytest_delivers_that_test_as_its_ci_test(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.run.validation import completion

    assert contract_mod.generates_e2e(
        contract_mod.compile_contract(_load(tmp_path, _spec(tmp_path)), 4)
    )
    data = _load(tmp_path, _spec(tmp_path, {"core": {"e2e": {"pytest": LONG}}}))
    assert not contract_mod.generates_e2e(contract_mod.compile_contract(data, 4))
    [(feature, nodes)] = contract_mod.e2e_pytest_nodes(data, 4).items()
    assert feature == "core" and set(nodes) == {LONG.format(member=m) for m in ("tep4", "dep4")}
    # Delivery holds the pytest test to the CI registration, not the e2e test the run never writes.
    workflow = _workflow(tmp_path, data)
    workflow._gate_env = lambda: _environment(world_size=4)
    workflow._git = lambda *_a, **_k: ""
    found = {c.name: c for c in completion.delivery_report(workflow).checks}
    assert found["tests:accuracy-file"].detail == "missing: tests/x/test_a.py"
    assert "no test-db list can name it" in found["tests:test-db"].detail
    # Preflight says what the target's CI test is, and refuses a run that would have none.
    [said] = preflight.check_ci_test(data, 4)
    assert said.startswith("CI test: no test of datasets is owed") and "`core.e2e`" in said
    off = _load(tmp_path, _spec(tmp_path, {"core": {"e2e": {"enabled": False}}}))
    with pytest.raises(preflight.PreflightError, match="its target would have no CI test"):
        preflight.check_ci_test(off, 4)
    assert preflight.check_ci_test(_load(tmp_path, _spec(tmp_path)), 4) == []
    assert preflight.check_ci_test(_load(tmp_path, _spec(tmp_path, profile="smoke")), 4) == []


@pytest.mark.parametrize(
    "tests, says",
    [
        # A flow test the profile does not derive is not there to change or turn off.
        ({"core": {"serve": {"stage": "delivery"}}}, "changes a test the flow does not derive"),
        ({"core": {"serve": {"enabled": False}}}, "turns off a test the flow does not derive"),
        # trtllm-serve sends the boot prompts only.
        ({"core": {"e2e": {"serve": True}}}, "its datasets are [generate]"),
        # A test's own settings need what they apply to.
        (
            {"core": {"t": {"purpose": "p", "pytest": ROUTING, "config": {"max_seq_len": 8}}}},
            "this test has none",
        ),
        (
            {
                "core": {
                    "t": {
                        "purpose": "p",
                        "datasets": ["generate"],
                        "serve": True,
                        "extra_checks": [SPARSE],
                    }
                }
            },  # fmt: skip
            "this test runs none there",
        ),
        (
            {
                "core": {
                    "t": {
                        "purpose": "p",
                        "datasets": ["gsm8k"],
                        "extra_checks": ["gsm8k"],
                    }
                }
            },  # fmt: skip
            "named like its datasets",
        ),
        ({"core": {"e2e": {"datasets": ["generate"], "evaluator_kwargs": {"x": 1}}}}, "runs none"),
    ],
)
def test_an_entry_that_finds_no_flow_test_or_cannot_run_is_refused_by_the_contract(
    tmp_path, tests, says
):
    data = _load(tmp_path, _spec(tmp_path, tests))
    with pytest.raises(task_schema.TaskSchemaError) as excinfo:
        contract_mod.compile_contract(data, world_size=4)
    assert says in str(excinfo.value)


def test_a_spec_test_is_owed_whatever_the_profile(tmp_path):
    data = _load(tmp_path, _spec(tmp_path, _tests(), profile="bringup"))
    keys = set(_contract(data))
    assert {"core:long_ctx@tep4", "core:long_ctx@dep4", "core:routing@tp2"} <= keys
    # The bringup profile gates the flow's own at the cheapest member only.
    assert [k for k in keys if k.startswith("core:e2e")] == ["core:e2e@tep4"]


def test_a_changed_entry_changes_the_check_and_its_purpose_does_not(tmp_path):
    tests = _tests()
    tests["core"]["long_ctx"]["members"] = ["tep4"]
    first = _contract(_load(tmp_path, _spec(tmp_path, tests)))
    assert "core:long_ctx@tep4" in first and "core:long_ctx@dep4" not in first
    tests["core"]["long_ctx"]["purpose"] = "another purpose"
    reworded = _contract(_load(tmp_path, _spec(tmp_path, tests)))
    assert reworded["core:long_ctx@tep4"].inputs == first["core:long_ctx@tep4"].inputs
    tests["core"]["long_ctx"]["timeout"] = 1200
    second = _contract(_load(tmp_path, _spec(tmp_path, tests)))
    assert first["core:long_ctx@tep4"].inputs != second["core:long_ctx@tep4"].inputs
    # The flow's own checks keep their verdicts.
    assert first["core:e2e@tep4"].inputs == second["core:e2e@tep4"].inputs


def test_transport_and_cache_env_settings_do_not_invalidate_check_inputs(tmp_path):
    base_spec = _spec(tmp_path)
    first = _contract(_load(tmp_path, base_spec))

    infra_spec = _spec(tmp_path)
    infra_spec["environment"]["env"].update(
        {
            "OMPI_MCA_btl_tcp_if_include": "bond0",
            "PRTE_ALLOW_RUN_AS_ROOT": "1",
            "PMIX_MCA_gds": "hash",
            "TMPDIR": "/var/tmp/run",
            "PIP_CACHE_DIR": "/scratch/pip",
            "NCCL_SOCKET_IFNAME": "bond0",
        }
    )
    with_infra = _contract(_load(tmp_path, infra_spec))
    assert with_infra["core:e2e@tep4"].inputs == first["core:e2e@tep4"].inputs

    for key, val in (
        ("TRTLLM_MODEL_CUSTOM_SWITCH", "rank"),
        ("LLM_MODELS_ROOT", "/alt/models"),
        ("NCCL_ALGO", "Ring"),
    ):
        semantic_spec = _spec(tmp_path)
        semantic_spec["environment"]["env"][key] = val
        with_semantic = _contract(_load(tmp_path, semantic_spec))
        assert with_semantic["core:e2e@tep4"].inputs != first["core:e2e@tep4"].inputs, key


def test_the_bring_up_holds_the_flows_own_engine_checks_only(tmp_path):
    tests = _tests()
    tests["core"]["routing"]["stage"] = "landing"
    tests["core"]["extra"] = {"purpose": "MMLU too", "datasets": ["mmlu"], "members": ["tep4"]}
    data = _load(tmp_path, _spec(tmp_path, tests))
    contract = contract_mod.compile_contract(data, world_size=4)
    owed = contract_mod.bringup_checks(contract)
    assert [c.key for c in owed] == ["core:e2e@tep4"]


def test_the_same_name_under_two_features_is_two_tests(tmp_path):
    spec = _spec(tmp_path, {"core": {"t": {"purpose": "p", "pytest": ROUTING}}})
    spec["features"] = ["mtp"]
    spec["verification"]["mtp"] = {"t": {"purpose": "p", "pytest": ROUTING}}
    keys = set(_contract(_load(tmp_path, spec)))
    assert {"core:t@tp1", "mtp:t@tp1"} <= keys


# ----------------------------------------------------------------------------- the schema


@pytest.mark.parametrize(
    "tests, says",
    [
        ({"nope": {"t": {"purpose": "p", "pytest": ROUTING}}}, "names no feature"),
        ({"core": {"t": {"pytest": ROUTING}}}, "purpose"),
        ({"core": {"t": {"purpose": "p"}}}, "must say how it runs"),
        ({"core": {"t": {"purpose": "p", "pytest": ROUTING, "datasets": ["gsm8k"]}}}, "both"),
        ({"core": {"t": {"purpose": "p", "datasets": ["lambada"]}}}, "not in the catalog"),
        ({"core": {"t": {"purpose": "p", "datasets": ["gsm8k", "gsm8k"]}}}, "twice"),
        ({"core": {"t": {"purpose": "p", "datasets": ["gsm8k"], "devices": 1}}}, "module test"),
        ({"core": {"t": {"purpose": "p", "datasets": ["gsm8k"], "serve": True}}}, "[generate]"),
        ({"core": {"t": {"purpose": "p", "pytest": ROUTING, "serve": True}}}, "trtllm-serve"),
        ({"core": {"e2e": {"enabled": "no"}}}, "enabled"),
        ({"core": {"t": {"purpose": "p", "pytest": "/abs/test_x.py"}}}, "repository-relative"),
        ({"core": {"t": {"purpose": "p", "pytest": "tests/x/README.md"}}}, "repository-relative"),
        (
            {"core": {"t": {"purpose": "p", "pytest": ROUTING, "members": ["tp1"], "devices": 1}}},
            "both 'members'",
        ),
        ({"core": {"t": {"purpose": "p", "pytest": ROUTING, "stage": "nightly"}}}, "stage"),
        ({"core": {"t": {"purpose": "p", "pytest": ROUTING, "members": ["xx4"]}}}, "members"),
        ({"core": {"t": {"purpose": "p", "pytest": ROUTING, "members": ["unified"]}}}, "concrete"),
        ({"core": {"t": {"purpose": "p", "pytest": ROUTING, "devices": 0}}}, "devices"),
        ({"core": {"t": {"purpose": "p", "pytest": LONG}}}, "{member}"),
        (
            {"core": {"t": {"purpose": "p", "pytest": ROUTING, "env": {"MV2FLOW_MODEL": "x"}}}},
            "set by the flow",
        ),
        (
            {"core": {"t": {"purpose": "p", "pytest": ROUTING, "run": "pytest"}}},
            "not a key of a test",
        ),
        ({"core": {"t:x": {"purpose": "p", "pytest": ROUTING}}}, "name"),
        (
            {
                "core": {
                    "t": {
                        "purpose": "p",
                        "datasets": ["gsm8k"],
                        "config": {"tensor_parallel_size": 2},
                    }
                }
            },
            "decided by the member and the feature",
        ),
        (
            {
                "core": {
                    "t": {
                        "purpose": "p",
                        "datasets": ["gsm8k"],
                        "config": {"speculative_config": {}},
                    }
                }
            },
            "a configuration the run delivers is a variant",
        ),
        ({"core": {"t": {"purpose": "p", "datasets": ["gsm8k"], "config": {}}}}, "LLM-API options"),
        (
            {"core": {"t": {"purpose": "p", "pytest": ROUTING, "evaluator_kwargs": {"x": 1}}}},
            "a pytest test runs none",
        ),
        # An extra check is named by its function, takes no arguments, and judges datasets.
        (
            {
                "core": {
                    "t": {
                        "purpose": "p",
                        "datasets": ["gsm8k"],
                        "extra_checks": {SPARSE: {"tokens": 8}},
                    }
                }
            },  # fmt: skip
            "nonempty list of extra checks' names",
        ),
        ({"core": {"t": {"purpose": "p", "datasets": ["gsm8k"], "extra_checks": []}}}, "nonempty"),
        (
            {
                "core": {
                    "t": {
                        "purpose": "p",
                        "datasets": ["gsm8k"],
                        "extra_checks": ["tests/x/c.py::f"],
                    }
                }
            },  # fmt: skip
            "named by its function",
        ),
        (
            {"core": {"t": {"purpose": "p", "datasets": ["gsm8k"], "extra_checks": ["_helper"]}}},
            "named by its function",
        ),
        (
            {
                "core": {
                    "t": {"purpose": "p", "datasets": ["gsm8k"], "extra_checks": [SPARSE, SPARSE]}
                }
            },
            "twice",
        ),
        (
            {"core": {"t": {"purpose": "p", "pytest": ROUTING, "extra_checks": [SPARSE]}}},
            "asserts in its own code",
        ),
        (
            {
                "core": {"t": {"purpose": "p", "pytest": ROUTING}},
                "default": {"t": {"purpose": "p", "pytest": ROUTING}},
            },
            "names no feature",
        ),
        ({"tests": {"core": {"u": {"purpose": "p", "pytest": ROUTING}}}}, "names no feature"),
    ],
)
def test_an_entry_the_schema_refuses(tmp_path, tests, says):
    with pytest.raises(task_schema.TaskSchemaError) as excinfo:
        _load(tmp_path, _spec(tmp_path, tests))
    assert says in str(excinfo.value)


def test_an_entry_of_a_flow_tests_name_needs_neither_purpose_nor_a_way_to_run(tmp_path):
    _load(tmp_path, _spec(tmp_path, {"core": {"e2e": {"stage": "delivery"}}}))
    _load(tmp_path, _spec(tmp_path, {"core": {"boot": {"enabled": False}}}))


# ----------------------------------------------------------------------------- preflight


def _tree(repo: Path) -> None:
    (repo / "tests" / "x").mkdir(parents=True, exist_ok=True)
    (repo / "tests" / "x" / "test_a.py").write_text(
        "class TestA:\n    def test_long(self):\n        pass\n", encoding="utf-8"
    )
    (repo / "tests" / "x" / "test_b.py").write_text("def test_route():\n    pass\n")
    runner = repo / e2e.RUNNER_MODULE
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text("", encoding="utf-8")


def _row(repo: Path, dataset: str, score: float, model: str = "Qwen/Qwen3-8B") -> None:
    path = repo / e2e.REFERENCES_DIR / f"{dataset}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({model: [{"accuracy": score}]}), encoding="utf-8")


def test_preflight_holds_each_test_to_what_the_tree_holds(tmp_path):
    data = _load(tmp_path, _spec(tmp_path, _tests()))
    repo = Path(data["trtllm_repo_path"])
    # A tree with no runner of the generated e2e test predates it.
    with pytest.raises(preflight.PreflightError, match="this tree predates it"):
        preflight.check_tests(data, 4)
    _tree(repo)
    notes = preflight.check_tests(data, 4)
    assert any("`core.long_ctx`" in note and "delivery" in note for note in notes)
    tests = _tests()
    tests["core"]["long_ctx"]["pytest"] = "tests/x/test_a.py::TestA::test_gone[{member}]"
    data = _load(tmp_path, _spec(tmp_path, tests))
    with pytest.raises(preflight.SpecInconsistencyError, match="defines no `TestA::test_gone`"):
        preflight.check_tests(data, 4)
    # A benchmark beyond the feature's own needs a references row for the model.
    data = _load(tmp_path, _spec(tmp_path, {"core": {"e2e": {"datasets": ["gsm8k", "mmlu"]}}}))
    with pytest.raises(preflight.SpecInconsistencyError, match="mmlu has no references row"):
        preflight.check_accuracy_anchors(data, world_size=4)
    _row(repo, "mmlu", 70.0)
    assert any(
        "mmlu" in note and "= 70 " in note for note in preflight.check_accuracy_anchors(data)
    )


def _hooks(repo: Path) -> tuple[str, str]:
    """A tree with a shared extra-checks file and the target's own; their paths."""
    target_file, shared_file = e2e.extra_check_files(FAMILY, TARGET)
    for path, text in (
        (shared_file, "def shared(result):\n    return ''\n\n\ndef both(result):\n    return ''\n\n\n"
                      "def takes_args(result, *, tokens):\n    return ''\n"),
        (target_file, "def own(result):\n    return ''\n\n\ndef both(result):\n    return ''\n"),
    ):  # fmt: skip
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text, encoding="utf-8")
    return target_file, shared_file


def test_an_extra_check_is_found_by_name_in_the_targets_file_then_the_shared_one(tmp_path):
    target_file, shared_file = _hooks(tmp_path)
    with (tmp_path / target_file).open("a") as source:
        source.write("async def later(result):\n    assert False\n")
    found, problems = e2e.resolve_extra_checks(
        tmp_path, FAMILY, TARGET, ["own", "shared", "both", "takes_args", "gone", "later"]
    )
    assert any("later must be a synchronous function" in problem for problem in problems)
    assert found == {"own": f"{target_file}::own", "shared": f"{shared_file}::shared"}
    assert any("both is defined in" in p and "one name, one check" in p for p in problems)
    assert any("takes_args is not f(result)" in p for p in problems)
    assert any("gone is defined in none of" in p for p in problems)


def test_judge_digest_before_generation_follows_module_level_definitions(tmp_path):
    target, shared = _hooks(tmp_path)
    path = tmp_path / target
    path.write_text('"""\ndef shared(result): pass\n"""\n')

    def digest():
        return e2e.extra_checks_digest(tmp_path, FAMILY, TARGET, ["shared"])

    original = digest()
    path.write_text(path.read_text() + "# not a definition\n")
    assert digest() == original
    shared_path = tmp_path / shared
    shared_path.write_text(shared_path.read_text().replace("def shared(", "def  shared("))
    assert digest() != original
    changed = digest()
    shared_path.write_text(shared_path.read_text() + "# revised judge\n")
    assert digest() != changed


def test_preflight_holds_an_extra_check_to_what_the_tree_defines(tmp_path):
    tests = {"core": {"sparse": {"purpose": "p", "datasets": ["gsm8k"], "extra_checks": ["gone"]}}}
    data = _load(tmp_path, _spec(tmp_path, tests))
    repo = Path(data["trtllm_repo_path"])
    _tree(repo)
    target_file, _ = _hooks(repo)
    with pytest.raises(
        preflight.SpecInconsistencyError, match="extra check gone is defined in none"
    ):
        preflight.check_tests(data, 4, family=FAMILY, target_rel=TARGET)
    tests["core"]["sparse"]["extra_checks"] = ["own"]
    data = _load(tmp_path, _spec(tmp_path, tests))
    notes = preflight.check_tests(data, 4, family=FAMILY, target_rel=TARGET)
    assert f"test `core.sparse`: extra check {target_file}::own" in notes


def test_the_trees_shared_extra_checks_are_found_by_name():
    repo = Path(__file__).resolve().parents[4]
    found, problems = e2e.resolve_extra_checks(repo, "no_family", "x/no_target", [SPARSE])
    assert found == {SPARSE: f"{e2e.SHARED_EXTRA_CHECKS}::{SPARSE}"}, problems


def test_a_speculators_benchmark_needs_the_row_its_engine_is_matched_to(tmp_path):
    spec = _spec(tmp_path, features=["mtp"], members=["tep4"])
    spec["accuracy"]["reference_yaml"] = f"{e2e.REFERENCES_DIR}/gsm8k.yaml"
    data = _load(tmp_path, spec)
    repo = Path(data["trtllm_repo_path"])
    _row(repo, "gsm8k", 80.0)  # a row without spec_dec_algo, and no other
    assert accuracy_checks.reference_discriminators(data, "core") is None
    assert accuracy_checks.reference_discriminators(data, "mtp") == {"spec_dec_algo": "MTP"}
    # accuracy_core matches the engine's spec_dec_algo, so preflight does too.
    with pytest.raises(preflight.PreflightError, match="unit `mtp`") as excinfo:
        preflight.check_accuracy_anchors(data)
    assert "The row needs spec_dec_algo: MTP" in str(excinfo.value)
    rows = [{"accuracy": 80.0}, {"spec_dec_algo": "MTP", "accuracy": 79.0}]
    (repo / e2e.REFERENCES_DIR / "gsm8k.yaml").write_text(yaml.safe_dump({"Qwen/Qwen3-8B": rows}))
    preflight.check_accuracy_anchors(data)
    assert accuracy_checks.lookup_reference_row(data, "mtp", "gsm8k").score == 79.0
    assert accuracy_checks.lookup_reference_row(data, "core", "gsm8k").score == 80.0
    # A spec that names another spec_dec_algo than the engine runs is refused.
    spec["accuracy"]["discriminators"] = {"mtp": {"spec_dec_algo": "Eagle3"}}
    with pytest.raises(preflight.PreflightError, match="but its engine runs 'MTP'"):
        preflight.check_accuracy_anchors(_load(tmp_path, spec))


def test_verification_defined_follows_a_base_class_of_the_tree(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "base.py").write_text(
        "class Base:\n    def test_x(self):\n        pass\n"
    )
    (tmp_path / "tests" / "test_c.py").write_text(
        "from tests.base import Base\n\nclass TestC(Base):\n    pass\n"
    )
    there, _ = verification_mod.defined(tmp_path, "tests/test_c.py::TestC::test_x[tep4]")
    assert there is True
    there, said = verification_mod.defined(tmp_path, "tests/test_c.py::TestC::test_y")
    assert there is False and "test_y" in said


def test_verification_defined_rejects_a_node_whose_file_is_outside_the_tree(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (tmp_path / "test_out.py").write_text("def test_x():\n    pass\n")
    there, said = verification_mod.defined(repo, "../test_out.py::test_x")
    assert there is False and "outside the tree" in said
    (repo / "tests" / "test_link.py").symlink_to(tmp_path / "test_out.py")
    there, said = verification_mod.defined(repo, "tests/test_link.py::test_x")
    assert there is False and "outside the tree" in said
    (repo / "tests" / "test_in.py").write_text("def test_x():\n    pass\n")
    there, _ = verification_mod.defined(repo, "tests/test_in.py::test_x")
    assert there is True


def test_nodes_requires_pytest_even_at_one_and_deployment_datasets_must_be_names(tmp_path):
    # `nodes: 1` on a test of datasets would drop its members and run it at the cheapest only.
    spec = _spec(tmp_path, {"core": {"e2e": {"nodes": 1}}})
    with pytest.raises(task_schema.TaskSchemaError, match="nodes' runs one pytest process"):
        _load(tmp_path, spec)
    spec["verification"]["core"]["e2e"] = {
        "pytest": "tests/x/test_a.py::TestA::test_long",
        "nodes": 1,
        "devices": 4,
    }
    assert _test(_load(tmp_path, spec), "core", "e2e").gang_nodes == 1
    stated = tmp_path / "stated"
    stated.mkdir()
    for name in ("config", "context", "generation"):
        (stated / f"{name}.yaml").write_text("{}\n", encoding="utf-8")
    deployment = {
        name: str(stated / f"{name}.yaml") for name in ("config", "context", "generation")
    }
    spec = _spec(
        tmp_path,
        {"disagg": {"e2e": {"deployment": deployment, "datasets": [["gsm8k"]]}}},
        features=["disagg"],
    )
    with pytest.raises(task_schema.TaskSchemaError, match="must name one benchmark"):
        _load(tmp_path, spec)


# ----------------------------------------------------------------------------- the e2e test


def _environment(world_size: int = 4) -> RunEnvironment:
    return RunEnvironment(kind="local", python="python3", world_size=world_size)


def _test(data, feature: str, name: str) -> verification_mod.Test:
    return next(
        t
        for t in contract_mod.run_tests(data, world_size=4)
        if (t.feature, t.name) == (feature, name)
    )


def test_a_case_is_the_features_configuration_at_the_member_and_its_datasets(tmp_path):
    spec = _spec(tmp_path, features=["mtp"])
    spec["accuracy"]["acceptance"] = {"mtp": {"min_absolute": 1.8, "floor_source": "ref drafter"}}
    spec["accuracy"]["acceptance"]["prompts"] = ["Count to ten."] * 4
    spec["accuracy"]["evaluator_kwargs"] = {"apply_chat_template": True}
    data = _load(tmp_path, spec)
    case = e2e.build_case(_environment(), data, _test(data, "mtp", "e2e"), "dep4", ["mtp"])
    assert case["id"] == "mtp-e2e-dep4" and case["devices"] == 4
    llm = case["llm"]
    assert llm["modeling_v2"] == "require" and "model" not in llm
    assert llm["enable_attention_dp"] and llm["speculative_config"]["decoding_type"] == "MTP"
    # A path under the models root is written for CI's own root.
    assert llm["speculative_config"]["speculative_model"] == "${LLM_MODELS_ROOT}/Qwen3-8B"
    generate, gsm8k, acceptance = case["datasets"]
    assert generate["kind"] == "generate" and generate["prompts"] and not generate["reuse_probe"]
    assert gsm8k == {
        "name": "gsm8k",
        "kind": "benchmark",
        "task": "GSM8K",
        "extra_acc_spec": None,
        "evaluator_kwargs": {"apply_chat_template": True},
    }
    assert acceptance["floor"] == 1.8 and acceptance["floor_source"] == "ref drafter"
    assert acceptance["workload"]["prompts"] == ["Count to ten."] * 4
    document = e2e.build_cases(data, "Qwen/Qwen3-8B", [case])
    assert document["model_dir"] == "${LLM_MODELS_ROOT}/Qwen3-8B" and document["version"] == 1


@pytest.mark.parametrize("ranks, limit", [(4, 16), (16, 4)])
def test_dep_case_shares_global_engine_and_capture_batches_once(tmp_path, ranks, limit):
    member = f"dep{ranks}"
    batches = [1, 2, 4, 8, 16, 32, 64]
    graphs = {"max_batch_size": 64, "batch_sizes": batches, "enable_padding": True}
    data = _spec(
        tmp_path,
        members=[member],
        variants={"capture": {"llm_api_options": {"cuda_graph_config": graphs}}},
    )
    data["accuracy"]["max_batch_size"] = 64
    spec = check_config.variant_spec(data, "capture", world_size=ranks)
    test = _test(data, "capture", "e2e")
    llm = e2e.build_case(_environment(ranks), spec, test, member, [])["llm"]
    assert llm["max_batch_size"] == limit
    assert llm["cuda_graph_config"] == {
        "max_batch_size": limit,
        "batch_sizes": [b for b in batches if b <= limit],
        "enable_padding": True,
    }
    assert spec["variants"]["capture"]["llm_api_options"]["cuda_graph_config"] == graphs


def test_chunk_probe_uses_final_accuracy_and_test_limits(tmp_path):
    data = _spec(
        tmp_path,
        variants={
            "chunked": {
                "runtime": {"chunked_prefill": True},
                "llm_api_options": {"max_num_tokens": 512},
            }
        },
    )
    data["accuracy"]["max_seq_len"] = 1024
    spec = check_config.variant_spec(data, "chunked", world_size=4)
    test = _test(data, "chunked", "e2e")

    def case(entry):
        return e2e.build_case(_environment(), spec, entry, "tep4", [])

    assert case(test)["datasets"][0]["chunk_probe_tokens"] == 1022
    limited = case(replace(test, config={"max_seq_len": 515}))
    assert limited["llm"]["max_seq_len"] == 515
    assert limited["datasets"][0]["chunk_probe_tokens"] == 513
    spec["accuracy"]["max_seq_len"] = 512
    with pytest.raises(ValueError, match="max_seq_len 512.*leave no room"):
        case(test)


def _tree_runner(repo: Path = Path(__file__).resolve().parents[4]):
    """The tree's reader of ``e2e_cases.yaml``, from the checkout this test runs in."""
    path = repo / e2e.RUNNER_MODULE
    if not (repo / "tensorrt_llm").is_dir() and not path.is_file():
        pytest.skip("standalone agent-flow checkout")
    assert path.is_file(), f"TensorRT-LLM checkout is missing its E2E runner: {path}"
    spec = importlib.util.spec_from_file_location("mv2_tree_e2e_runner", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


def test_a_case_scores_gsm8k_under_the_inferencex_protocol_when_its_test_names_it(tmp_path):
    # A model that reasons first is scored as InferenceX does: the chat template, a 12288-token
    # budget and strict-match, which accuracy_core's GSM8KInferenceX task carries itself.
    tests = {"core": {"e2e": {"datasets": ["generate", "gsm8k_inferencex"]}}}
    data = _load(tmp_path, _spec(tmp_path, tests))
    case = e2e.build_case(_environment(), data, _test(data, "core", "e2e"), "dep4", [])
    [benchmark] = [d for d in case["datasets"] if d["kind"] == "benchmark"]
    assert (benchmark["name"], benchmark["task"]) == ("gsm8k_inferencex", "GSM8KInferenceX")
    parsed = _tree_runner().parse_cases(e2e.build_cases(data, "Qwen/Qwen3-8B", [case]))[0]
    assert [d["task"] for d in parsed["datasets"] if d["kind"] == "benchmark"] == [
        "GSM8KInferenceX"
    ]


@pytest.mark.parametrize(
    "acceptance",
    [
        None,  # no floor, the default: the drafter is held to 1.0 alone
        {"mtp": {"min_absolute": 1.8}},  # a floor that does not say where it was measured
        {"mtp": {"min_absolute": 1.8, "floor_source": "ref drafter"}},
    ],
)
def test_the_trees_runner_reads_the_cases_the_flow_writes(tmp_path, acceptance):
    spec = _spec(tmp_path, features=["mtp"])
    if acceptance is not None:
        spec["accuracy"]["acceptance"] = acceptance
    data = _load(tmp_path, spec)
    cases = [
        e2e.build_case(_environment(), data, _test(data, feature, "e2e"), "dep4", features)
        for feature, features in (("core", []), ("mtp", ["mtp"]))
    ]
    text = e2e.render_cases(e2e.build_cases(data, "Qwen/Qwen3-8B", cases))
    parsed = _tree_runner().parse_cases(yaml.safe_load(text))
    assert [case["id"] for case in parsed] == ["core-e2e-dep4", "mtp-e2e-dep4"]


def test_e2e_cases_carry_per_unit_model_key_and_tree_runner_reads_each(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import e2e_tests

    spec = _spec(tmp_path, features=["mtp"])
    spec["accuracy"]["model_key"] = {"core": "org/base-model", "mtp": "org/mtp-model"}
    data = _load(tmp_path, spec)
    contract = contract_mod.compile_contract(data, world_size=4)
    workflow = SimpleNamespace(
        task_data=data,
        _contract=contract,
        _preflight=SimpleNamespace(family="qwen", target_rel="qwen3_8b__sm_103__default"),
        _gate_env=lambda: _environment(),
        workspace=tmp_path / "ws",
    )
    document = e2e_tests.cases(workflow)
    assert document["model_name"] == "org/base-model"
    by_id = {c["id"]: c for c in document["cases"]}
    assert "model_name" not in by_id["core-e2e-tep4"]
    assert by_id["mtp-e2e-tep4"]["model_name"] == "org/mtp-model"
    parsed = {
        c["id"]: c for c in _tree_runner().parse_cases(yaml.safe_load(e2e.render_cases(document)))
    }
    assert parsed["core-e2e-tep4"]["model_name"] == "org/base-model"
    assert parsed["mtp-e2e-tep4"]["model_name"] == "org/mtp-model"


def test_lookup_reference_row_matches_discriminators_only_and_honors_explicit_threshold(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.checks import accuracy as accuracy_mod
    from agent_flow.workflows.trtllm_modeling_v2.checks import eval_score

    refs = tmp_path / "tests" / "integration" / "defs" / "accuracy" / "references"
    refs.mkdir(parents=True)
    (refs / "gsm8k.yaml").write_text(
        yaml.safe_dump(
            {
                "deepseek-ai/DeepSeek-V4.1-Flash": [
                    {
                        "quant_algo": "FP8_BLOCK_SCALES",
                        "kv_cache_quant_algo": "FP8",
                        "spec_dec_algo": "DSpark",
                        "accuracy": 93.3283,
                        "threshold": 91.0,
                        "num_samples": 1319,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    spec = {
        "trtllm_repo_path": str(tmp_path),
        "checkpoint_path": str(tmp_path / "ckpt"),
        "features": ["dspark"],
        "accuracy": {
            "model_key": "deepseek-ai/DeepSeek-V4.1-Flash",
            "discriminators": {
                "dspark": {
                    "quant_algo": "FP8_BLOCK_SCALES",
                    "kv_cache_quant_algo": "FP8",
                }
            },
        },
    }
    row = accuracy_mod.lookup_reference_row(spec, "dspark", "gsm8k")
    assert row.score == pytest.approx(93.3283)
    assert row.entry["threshold"] == 91.0
    threshold = eval_score.hypothesis_threshold(tmp_path, "GSM8K", row.score, row=row.entry)
    assert threshold is not None
    assert threshold.explicit is True
    assert threshold.value == pytest.approx(91.0)
    assert threshold.holds(91.0) and not threshold.holds(90.9)


def test_bare_disagg_pytest_is_not_whole_model_and_does_not_wrap_in_launcher(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.checks import user_tests

    spec = _spec(
        tmp_path,
        {"disagg": {"e2e": {"pytest": "tests/integration/defs/accuracy/test_disagg.py::test_x"}}},
        features=["disagg"],
    )
    data = _load(tmp_path, spec)
    tests = {(t.feature, t.name): t for t in contract_mod.run_tests(data, world_size=4)}
    disagg_test = tests[("disagg", "e2e")]
    assert disagg_test.runner == verification_mod.RUN_PYTEST
    assert not disagg_test.whole_model
    assert disagg_test.devices == 4
    assert disagg_test.gang_nodes == 1

    commands: list[str] = []

    def fake_runner(cmd, _cwd, _timeout):
        commands.append(cmd)
        # Write a passing JUnit XML at the path requested by --junitxml=...
        invocation = shlex.split(cmd)
        # The one-process launcher puts its scrub and exec inside bash -c.
        for tok in shlex.split(invocation[invocation.index("-c") + 1]):
            if tok.startswith("--junitxml="):
                xml_path = Path(tok.split("=", 1)[1])
                xml_path.parent.mkdir(parents=True, exist_ok=True)
                xml_path.write_text(
                    '<testsuite tests="1" failures="0" errors="0" skipped="0">'
                    '<testcase classname="t" name="test_x"/></testsuite>',
                    encoding="utf-8",
                )
        return SimpleNamespace(
            returncode=0, stdout="", stderr="", timed_out=False, infrastructure=""
        )

    res = user_tests.run_user_test(
        _environment(),
        task_data=data,
        test=disagg_test,
        workdir=tmp_path / "work with spaces",
        runner=fake_runner,
        member="tp4",
        features=["disagg"],
    )
    assert res.passed, res.detail
    assert len(commands) == 1
    assert "trtllm-llmapi-launch" not in commands[0]
    assert "TLLM_WORKER_USE_SINGLE_PROCESS=1" in commands[0]


def test_a_tests_own_settings_lay_over_its_features_and_change_what_it_reads(tmp_path):
    sparse = {
        "purpose": "past the TopK budget the indexer runs and LongBench v2 holds",
        "datasets": ["longbench_v2"],
        "config": {
            "max_seq_len": 131072,
            "enable_chunked_prefill": True,
            "kv_cache_config": {"free_gpu_memory_fraction": 0.5},
        },
        "evaluator_kwargs": {"num_fewshot": 20},
        "extra_checks": [SPARSE],
    }
    spec = _spec(tmp_path, {"core": {"sparse": sparse}})
    spec["accuracy"].update(max_seq_len=5120, evaluator_kwargs={"apply_chat_template": True})
    data = _load(tmp_path, spec)
    test = _test(data, "core", "sparse")
    assert test.config["max_seq_len"] == 131072 and test.extra_checks == (SPARSE,)
    with pytest.raises(ValueError, match="were not looked up in the tree"):
        e2e.build_case(_environment(), data, test, "tep4", [])
    node = f"{e2e.SHARED_EXTRA_CHECKS}::{SPARSE}"
    case = e2e.build_case(_environment(), data, test, "tep4", [], {SPARSE: node})
    llm = case["llm"]
    # The test's options are the engine's last word, over accuracy.max_seq_len too; a nested
    # block keeps the feature's other keys.
    assert llm["max_seq_len"] == 131072 and llm["enable_chunked_prefill"] is True
    assert llm["kv_cache_config"] == {"enable_block_reuse": False, "free_gpu_memory_fraction": 0.5}
    assert llm["tensor_parallel_size"] == 4 and llm["modeling_v2"] == "require"
    (longbench,) = case["datasets"]
    assert longbench["evaluator_kwargs"] == {"apply_chat_template": True, "num_fewshot": 20}
    assert case["extra_checks"] == [{"check": node}]
    # The flow's e2e, which sets none of them, is built as before.
    e2e_case = e2e.build_case(_environment(), data, _test(data, "core", "e2e"), "tep4", [])
    assert e2e_case["llm"]["max_seq_len"] == 5120
    assert "extra_checks" not in e2e_case
    # A test's settings are part of what its check reads.
    plain = _contract(_load(tmp_path, _spec(tmp_path, {"core": {"sparse": {
        k: v for k, v in sparse.items() if k != "config"}}})))  # fmt: skip
    assert plain["core:sparse@tep4"].inputs != _contract(data)["core:sparse@tep4"].inputs


def test_a_whole_model_pytest_test_is_handed_its_own_config_too(tmp_path):
    tests = {"core": {"long": {"purpose": "p", "pytest": LONG, "members": ["tep4"],
                               "config": {"max_seq_len": 65536}}}}  # fmt: skip
    data = _load(tmp_path, _spec(tmp_path, tests))
    work = tmp_path / "gate"
    handed = user_tests.handover(
        _environment(), data, _test(data, "core", "long"), member="tep4", features=[], workdir=work
    )
    options = yaml.safe_load(Path(handed[verification_mod.LLM_OPTIONS_ENV]).read_text())
    assert options["max_seq_len"] == 65536 and options["tensor_parallel_size"] == 4


def test_a_test_another_measures_on_the_same_engine_is_answered_by_it(tmp_path):
    tests = {
        "mtp": {
            "mtp_gsm8k": {"purpose": "p", "datasets": ["gsm8k"], "stage": "delivery"},
            "longer": {"purpose": "p", "datasets": ["gsm8k"], "config": {"max_seq_len": 9000}},
        },
        "core": {"again": {"purpose": "p", "datasets": ["generate", "gsm8k"]}},
    }
    contract = contract_mod.compile_contract(
        _load(tmp_path, _spec(tmp_path, tests, features=["mtp"], members=["tep4"])), world_size=4
    )
    checks = {c.key: c for c in contract.checks}
    # The same feature, member and settings, its datasets among the e2e's: one run answers both.
    assert checks["mtp:mtp_gsm8k@tep4"].answered_by == "mtp:e2e@tep4"
    assert any(n.startswith("mtp:mtp_gsm8k@tep4: answered by mtp:e2e@tep4") for n in contract.notes)
    # Other settings measure something else.
    assert checks["mtp:longer@tep4"].answered_by == ""
    # Of two that measure the same, the first answers the second, and is answered by none.
    assert checks["core:again@tep4"].answered_by == "core:e2e@tep4"
    assert checks["core:e2e@tep4"].answered_by == "" and checks["mtp:e2e@tep4"].answered_by == ""
    written = {f"{c['unit']}:{c['gate']}@{c['member']}": c for c in contract.as_dict()["checks"]}
    assert written["mtp:mtp_gsm8k@tep4"]["answered_by"] == "mtp:e2e@tep4"
    assert "answered_by" not in written["mtp:e2e@tep4"]


def test_a_relative_variant_is_judged_against_its_unit_only_where_both_measure_the_same(
    tmp_path,
):
    spec = _spec(tmp_path, members=["tep4"])
    spec["variants"] = {"kv_fp8": {"llm_api_options": {"kv_cache_config": {"dtype": "fp8"}}}}
    spec["verification"] = {
        "kv_fp8": {
            "long": {"purpose": "p", "datasets": ["mmlu"]},
            "shots": {
                "purpose": "p",
                "datasets": ["gsm8k"],
                "evaluator_kwargs": {"num_fewshot": 20},
            },
        }
    }
    checks = _contract(_load(tmp_path, spec))
    assert checks["kv_fp8:e2e@tep4"].after == "core:e2e@tep4"
    # Another benchmark, or the same under another protocol, has its own reference.
    assert checks["kv_fp8:long@tep4"].after == "" and checks["kv_fp8:shots@tep4"].after == ""


def test_the_generated_files_are_written_once_and_committed_as_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    identity = {
        "GIT_AUTHOR_NAME": "Run",
        "GIT_AUTHOR_EMAIL": "run@example.com",
        "GIT_COMMITTER_NAME": "Run",
        "GIT_COMMITTER_EMAIL": "run@example.com",
    }
    document = {"version": 1, "model_name": "m", "model_dir": "/m", "cases": []}
    changed = e2e.write_generated(repo, FAMILY, TARGET, document)
    test_path, cases_path = e2e.generated_paths(FAMILY, TARGET)
    assert set(changed) == {
        test_path,
        cases_path,
        f"{e2e.target_dir(FAMILY, TARGET)}/__init__.py",
        f"{e2e.ACCURACY_ROOT}/{FAMILY}/__init__.py",
    }
    text = (repo / test_path).read_text()
    assert "class TestModelingV2Qwen38bSm103Unified(LlmapiAccuracyTestHarness)" in text
    assert "from ..._e2e import load_cases, run_case" in text
    sha = e2e.commit_generated(repo, changed, TARGET, identity)
    assert sha
    policy = CommitPolicy(identity=None)
    assert audit_commits(repo, "HEAD", policy) == []  # signed off as its author
    # Written again from the same spec, nothing changes and nothing is committed.
    assert e2e.write_generated(repo, FAMILY, TARGET, document) == []
    assert e2e.commit_generated(repo, [], TARGET, identity) == ""
    # A task's own commit may not change the generated e2e test files.
    guarded = CommitPolicy(generated_paths=(test_path, cases_path))
    assert "generated by the run" in guarded.path_problem(cases_path)
    assert guarded.path_problem(f"{e2e.target_dir(FAMILY, TARGET)}/test_accuracy.py") == ""
    # Extra check files are audited rather than hard-blocked, and live in gate_inputs.
    from agent_flow.workflows.trtllm_modeling_v2.run.validation.completion import (
        extra_checks_audit_check,
    )
    from agent_flow.workflows.trtllm_modeling_v2.run.workflow import gate_inputs

    target_extra, shared_extra = e2e.extra_check_files(FAMILY, TARGET)
    assert guarded.path_problem(shared_extra) == ""
    assert guarded.path_problem(target_extra) == ""
    (repo / target_extra).write_text("def check(result):\n    return 'ok'\n", encoding="utf-8")
    inputs = gate_inputs({}, repo, target=(FAMILY, TARGET))
    assert shared_extra in inputs and target_extra in inputs
    # Modifying an extra check file on the branch surfaces a warning in the delivery report.
    base_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    # The audit commit's hook uses a tool supplied by the caller's PATH.
    tool = tmp_path / "audit-test-tool"
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    hook = repo / ".git/hooks/pre-commit"
    hook.write_text("#!/bin/sh\nexec audit-test-tool\n")
    hook.chmod(0o755)
    subprocess.run(["git", "-C", str(repo), "add", target_extra], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-s", "-m", "edit extra check"],
        check=True,
        env={**os.environ, **identity},
    )
    audit = extra_checks_audit_check(repo, FAMILY, TARGET, starting_commit=base_sha)
    assert audit is not None and audit.passed
    assert "WARNING" in audit.detail and target_extra in audit.detail


def test_preflight_checks_sparse_topk_exceeded_precondition(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForCausalLM"]}))
    spec = _spec(
        tmp_path,
        {"core": {"sparse": {"purpose": "p", "datasets": ["gsm8k"], "extra_checks": [SPARSE]}}},
    )
    spec["checkpoint_path"] = str(ckpt)
    data = _load(tmp_path, spec)
    repo = Path(data["trtllm_repo_path"])
    runner = repo / e2e.RUNNER_MODULE
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text("# runner stub\n", encoding="utf-8")
    (repo / e2e.SHARED_EXTRA_CHECKS).write_text(
        "def sparse_topk_exceeded(result):\n    return 'ok'\n", encoding="utf-8"
    )
    with pytest.raises(preflight.SpecInconsistencyError, match="no TopK budget"):
        preflight.check_tests(data, 4, family=FAMILY, target_rel=TARGET)

    # Providing index_topk in checkpoint config.json satisfies preflight.
    (ckpt / "config.json").write_text(
        json.dumps({"architectures": ["Qwen2ForCausalLM"], "index_topk": 2048})
    )
    preflight.check_tests(data, 4, family=FAMILY, target_rel=TARGET)

    # Variant-level llm_api_options.sparse_attention_config.index_topk also satisfies preflight.
    (ckpt / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForCausalLM"]}))
    vspec = _spec(
        tmp_path,
        {"sparse_v": {"e2e": {"datasets": ["gsm8k"], "extra_checks": [SPARSE]}}},
    )
    vspec["checkpoint_path"] = str(ckpt)
    vspec["variants"] = {
        "sparse_v": {
            "unit": "core",
            "llm_api_options": {"sparse_attention_config": {"index_topk": 2048}},
        }
    }
    vdata = _load(tmp_path, vspec)
    preflight.check_tests(vdata, 4, family=FAMILY, target_rel=TARGET)
    vspec["verification"]["sparse_v"]["e2e"]["config"] = {
        "sparse_attention_config": {"index_topk": None}
    }
    vdata = _load(tmp_path, vspec)
    with pytest.raises(preflight.SpecInconsistencyError, match="no TopK budget"):
        preflight.check_tests(vdata, 4, family=FAMILY, target_rel=TARGET)


def test_editing_extra_checks_invalidates_prior_pass_and_survives_revert_in_audit(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.run.validation.completion import (
        extra_checks_audit_check,
        record_judge_edit,
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    identity = {
        "GIT_AUTHOR_NAME": "Run",
        "GIT_AUTHOR_EMAIL": "run@example.com",
        "GIT_COMMITTER_NAME": "Run",
        "GIT_COMMITTER_EMAIL": "run@example.com",
    }
    target_extra, shared_extra = e2e.extra_check_files(FAMILY, TARGET)
    shared = repo / shared_extra
    shared.parent.mkdir(parents=True, exist_ok=True)
    shared.write_text("def sparse_topk_exceeded(r):\n    return 'v1'\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", shared_extra], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-s", "-m", "base"],
        check=True,
        env={**os.environ, **identity},
    )
    base_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()

    check_plain = contract_mod.Check("core", "e2e", "tep4", contract_mod.STAGE_LANDING, scores=True)
    check_sparse = contract_mod.Check(
        "core",
        "sparse_long",
        "tep4",
        contract_mod.STAGE_LANDING,
        scores=True,
        extra_checks=(SPARSE,),
    )
    contract = contract_mod.Contract(checks=(check_plain, check_sparse), confirm="core:e2e@tep4")
    status = contract_mod.ContractStatus.load(tmp_path / "ws")

    def judge_at(c, rev=None):
        return e2e.extra_checks_digest(repo, FAMILY, TARGET, c.extra_checks, commit=rev)

    # Both checks pass at base_sha (v1).
    v1_digest = judge_at(check_sparse, base_sha)
    status.record(
        "core",
        SimpleNamespace(name="e2e", member="tep4", passed=True, measured=80.0, detail="ok"),
        marker="m1",
    )
    status.record(
        "core",
        SimpleNamespace(name="sparse_long", member="tep4", passed=True, measured=80.0, detail="ok"),
        marker="m1",
        judge_digest=v1_digest,
    )
    ev1 = contract_mod.evaluate(contract, status, marker="m1", judge_digest=lambda c: judge_at(c))
    assert ev1.holds

    # Commit B modifies _extra_checks.py; only core:e2e passes at m2.
    shared.write_text("def sparse_topk_exceeded(r):\n    assert False\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", shared_extra], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-s", "-m", "tighten"],
        check=True,
        env={**os.environ, **identity},
    )
    record_judge_edit(tmp_path / "ws", "t1", [shared_extra])
    status.record(
        "core",
        SimpleNamespace(name="e2e", member="tep4", passed=True, measured=80.0, detail="ok"),
        marker="m2",
    )

    # Even though sparse_long previously PASSED and core:e2e passed at m2, sparse_long is now MISSING!
    ev2 = contract_mod.evaluate(contract, status, marker="m2", judge_digest=lambda c: judge_at(c))
    assert not ev2.holds
    assert [c.key for c in ev2.missing] == ["core:sparse_long@tep4"]

    # Even if a later commit reverts _extra_checks.py back to v1, audit still flags it!
    shared.write_text("def sparse_topk_exceeded(r):\n    return 'v1'\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", shared_extra], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-s", "-m", "revert"],
        check=True,
        env={**os.environ, **identity},
    )
    audit = extra_checks_audit_check(
        repo, FAMILY, TARGET, starting_commit=base_sha, workspace=tmp_path / "ws"
    )
    assert audit is not None and audit.passed
    assert "WARNING" in audit.detail and shared_extra in audit.detail
    assert "reverted before HEAD" in audit.detail


def test_answered_by_does_not_reuse_superset_for_subset_with_extra_checks(tmp_path):
    spec = _spec(
        tmp_path,
        {
            "core": {
                "short_sparse": {
                    "purpose": "short dataset with extra check",
                    "datasets": ["gsm8k"],
                    "extra_checks": [SPARSE],
                    "members": "tep4",
                },
                "long_sparse": {
                    "purpose": "superset dataset with same extra check",
                    "datasets": ["gsm8k", "longbench_v2"],
                    "extra_checks": [SPARSE],
                    "members": "tep4",
                },
            }
        },
    )
    data = _load(tmp_path, spec)
    checks = _contract(data)
    assert checks["core:short_sparse@tep4"].answered_by == ""


def test_bare_disagg_pytest_respects_session_gpus_per_node_for_wide_and_narrow_members(tmp_path):
    # Wide tep8 on 4-GPU sessions splits into 2 nodes x 4 devices (passes placement check).
    spec = _spec(
        tmp_path,
        {"disagg": {"e2e": {"pytest": "tests/integration/defs/accuracy/test_disagg.py::test_x"}}},
        features=["disagg"],
        members=["tep8"],
    )
    spool = tmp_path / "spool"
    spool.mkdir()
    spec["environment"] = {
        "kind": "session_spool",
        "python": "/usr/bin/python3",
        "spool": str(spool),
        "step_args": ["--container-image=/img.sqsh", "--container-name=c"],
        "sessions": [
            {"name": "g", "spool": str(spool), "role": "gates", "nodes": 2, "gpus_per_node": 4}
        ],
        "env": {"TMPDIR": "/scratch/tmp", "CLAUDE_CODE_TMPDIR": "/scratch/tmp"},
    }
    data = _load(tmp_path, spec)
    tests = {(t.feature, t.name): t for t in contract_mod.run_tests(data, world_size=8)}
    disagg_test = tests[("disagg", "e2e")]
    assert not disagg_test.whole_model
    assert disagg_test.devices == 4 and disagg_test.gang_nodes == 2
    assert preflight.check_disagg_placement(data, 8)

    # Narrow tp1 on 4-GPU node reserves 2 devices for context + generation engines.
    spec2 = _spec(
        tmp_path,
        {"disagg": {"e2e": {"pytest": "tests/integration/defs/accuracy/test_disagg.py::test_x"}}},
        features=["disagg"],
        members=["tp1"],
    )
    # No capacity declaration: one context worker and one generation worker.
    data2 = _load(tmp_path, spec2)
    t2 = {(t.feature, t.name): t for t in contract_mod.run_tests(data2, world_size=1)}[
        ("disagg", "e2e")
    ]
    assert not t2.whole_model and t2.devices == 2 and t2.gang_nodes == 1

    spec["environment"]["sessions"].insert(
        0,
        {
            "name": "w",
            "spool": str(spool / "work"),
            "role": "work",
            "nodes": 1,
            "gpus_per_node": 8,
        },
    )
    session_test = _test(_load(tmp_path, spec), "disagg", "e2e")
    assert (session_test.devices, session_test.gang_nodes) == (4, 2)
    spec["verification"]["disagg"]["e2e"].update(devices=2, nodes=1)
    explicit = _test(_load(tmp_path, spec), "disagg", "e2e")
    assert (explicit.devices, explicit.gang_nodes) == (2, 1)
    spec2["verification"]["disagg"] = {"custom": {"purpose": "test the hop", "pytest": ROUTING}}
    custom = _test(_load(tmp_path, spec2), "disagg", "custom")
    assert (custom.devices, custom.gang_nodes) == (2, 1)


def test_reference_lookup_first_match_and_extra_acc_spec_propagation(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.checks import accuracy as accuracy_mod

    refs = tmp_path / "tests" / "integration" / "defs" / "accuracy" / "references"
    refs.mkdir(parents=True)
    # First-match behavior matching accuracy_core (e.g. Nemotron-Super-V3 duplicate 5-key rows).
    (refs / "gsm8k.yaml").write_text(
        yaml.safe_dump(
            {
                "nvidia/Nemotron-Super-V3": [
                    {"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8", "accuracy": 91.5},
                    {
                        "quant_algo": "NVFP4",
                        "kv_cache_quant_algo": "FP8",
                        "mtp_enabled": True,
                        "accuracy": 90.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    row = accuracy_mod.load_reference_entry(
        refs / "gsm8k.yaml",
        "nvidia/Nemotron-Super-V3",
        discriminators={"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8"},
    )
    assert row["accuracy"] == 91.5

    # extra_acc_spec in accuracy.discriminators is written into the e2e benchmark dataset.
    spec = _spec(tmp_path)
    spec["accuracy"]["discriminators"] = {"quant_algo": "FP8", "extra_acc_spec": "h20"}
    data = _load(tmp_path, spec)
    case = e2e.build_case(_environment(), data, _test(data, "core", "e2e"), "tep4", [])
    bench = next(d for d in case["datasets"] if d["kind"] == "benchmark")
    assert bench["extra_acc_spec"] == "h20"


def test_gate_cli_disagg_receives_staged_dataset(tmp_path, monkeypatch):
    from agent_flow.workflows.trtllm_modeling_v2.checks import disagg as disagg_mod
    from agent_flow.workflows.trtllm_modeling_v2.checks import gate_cli
    from agent_flow.workflows.trtllm_modeling_v2.checks import verdict as check_result
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import datasets as datasets_mod

    ws = tmp_path / "ws"
    ws.mkdir()
    stated = tmp_path / "stated"
    stated.mkdir()
    for name, body in (
        (
            "config.yaml",
            {"context_servers": {"num_instances": 1}, "generation_servers": {"num_instances": 1}},
        ),
        ("context.yaml", {"tensor_parallel_size": 1}),
        ("generation.yaml", {"tensor_parallel_size": 1}),
    ):
        (stated / name).write_text(yaml.safe_dump(body), encoding="utf-8")
    spec = _spec(
        tmp_path,
        {
            "disagg": {
                "e2e": {
                    "deployment": {
                        "config": str(stated / "config.yaml"),
                        "context": str(stated / "context.yaml"),
                        "generation": str(stated / "generation.yaml"),
                    }
                }
            }
        },
        features=["disagg"],
    )
    data = _load(tmp_path, spec)
    task_file = ws / "task.yaml"
    task_file.write_text(yaml.safe_dump(spec), encoding="utf-8")
    monkeypatch.setattr(datasets_mod, "wait", lambda _ws, _name: "/staged/gsm8k")

    seen: list[dict] = []

    def fake_run_disagg_gate(*args, **kwargs):
        seen.append(dict(kwargs["task_data"]))
        return check_result.GateResult(name="e2e", member="tep4", passed=True, detail="ok")

    monkeypatch.setattr(disagg_mod, "run_disagg_gate", fake_run_disagg_gate)
    disagg_test = next(
        t for t in contract_mod.run_tests(data, 4) if t.feature == "disagg" and t.name == "e2e"
    )
    args = SimpleNamespace(
        task=task_file,
        workdir=tmp_path / "gates",
        timeout=None,
        reference=[],
        datasets=None,
    )
    run = gate_cli.Run(
        args=args,
        declared=data,
        environment=_environment(),
        runner=lambda *_a, **_k: None,
        family=FAMILY,
        target_rel=TARGET,
        world=4,
    )
    result = run.check(disagg_test, data, "tep4", ["disagg"])
    assert result.passed
    assert seen and seen[0]["accuracy"]["dataset_path"] == "/staged/gsm8k"
    monkeypatch.setattr(
        datasets_mod, "wait", lambda *_: pytest.fail("explicit dataset must not wait")
    )
    data["accuracy"]["dataset_path"] = "/site/dataset"
    assert run.check(disagg_test, data, "tep4", ["disagg"]).passed
    assert seen[-1]["accuracy"]["dataset_path"] == "/site/dataset"


def _workflow(tmp_path, data):
    from agent_flow.workflows.trtllm_modeling_v2.run.workflow import TrtllmModelingV2Workflow

    workflow = TrtllmModelingV2Workflow(workspace=tmp_path / "ws")
    workflow.environment = _environment()
    workflow.task_data = data
    workflow._contract = contract_mod.compile_contract(data, world_size=4)
    workflow._preflight = SimpleNamespace(family=FAMILY, target_rel=TARGET)
    return workflow


def test_a_checkpoint_outside_the_models_root_is_said_when_the_test_is_written(tmp_path):
    from rich.console import Console

    from agent_flow.workflows.trtllm_modeling_v2.run.startup import e2e_tests

    def written(spec) -> str:
        workflow = _workflow(tmp_path, _load(tmp_path, spec))
        workflow._gate_env = lambda: _environment(world_size=4)
        workflow.dry_run = True
        console = Console(record=True, width=300)
        assert e2e_tests.write(workflow, console) == []
        return console.export_text()

    assert "CI cannot resolve" not in written(_spec(tmp_path))
    outside = _spec(tmp_path)
    del outside["environment"]["env"]["LLM_MODELS_ROOT"]
    said = written(outside)
    assert "`model_dir` in" in said and "which CI cannot resolve" in said


def test_a_benchmark_says_how_many_answers_stopped_at_the_output_limit() -> None:
    line = {"dataset": "gsm8k", "kind": "benchmark", "passed": True, "score": 52.0}
    assert "output limit" not in e2e.describe({**line, "tokens": {"requests": 1319, "cut": 0}})
    said = e2e.describe({**line, "tokens": {"requests": 1319, "cut": 628}})
    assert said.endswith("[628 of 1319 answers stopped at the output limit]")
    # The boot prompts may stop there by design: only a benchmark says it.
    boot = {"dataset": "generate", "kind": "generate", "passed": True}
    assert "output limit" not in e2e.describe({**boot, "tokens": {"requests": 3, "cut": 3}})


def test_a_check_runs_its_case_and_a_placeholder_row_becomes_its_first_score(tmp_path):
    data = _load(tmp_path, _spec(tmp_path))
    _row(Path(data["trtllm_repo_path"]), "gsm8k", 10.0)
    workflow = _workflow(tmp_path, data)
    check = _contract(data)["core:e2e@tep4"]
    seen = []

    def shell(command, env, timeout):
        seen.append(command)
        return e2e_answer(command, score=88.0)

    from agent_flow.workflows.trtllm_modeling_v2.infra.compute import ledger

    # Losing the controller after scoring but before publication must reproduce the job.
    for _ in range(2):
        with ledger.JobLedger(workflow.workspace / "jobs").scope(check.key):
            assert CheckRunner(workflow)._gate_call(check)(shell).passed
    assert seen[0] == seen[1]
    seen.clear()
    first = CheckRunner(workflow)._gate_call(check)(shell)
    assert first.passed and first.name == "e2e" and first.measured == 88.0, first.detail
    node = e2e.node_id(FAMILY, TARGET, "core", "e2e", "tep4")
    assert node.split("/")[-1] in seen[0] and e2e.RESULTS_ENV in seen[0]
    # The placeholder row judges the first run.
    assert f"{e2e.REFERENCES_ENV}=" in shlex.split(seen[0])
    assert "gsm8k passed (88" in first.detail
    second = CheckRunner(workflow)._gate_call(check)(shell)
    assert '{"gsm8k": 88.0}' in seen[1] and "replaced the placeholder 10" in second.detail


def test_a_relative_variant_is_judged_against_its_units_score_on_the_same_target(tmp_path):
    spec = _spec(tmp_path, members=["tep4"])
    spec["variants"] = {"kv_fp8": {"llm_api_options": {"kv_cache_config": {"dtype": "fp8"}}}}
    data = _load(tmp_path, spec)
    _row(Path(data["trtllm_repo_path"]), "gsm8k", 85.0)
    workflow = _workflow(tmp_path, data)
    checks = _contract(data)
    check = checks["kv_fp8:e2e@tep4"]
    assert check.after == "core:e2e@tep4"
    seen = []

    def shell(command, env, timeout):
        seen.append(command)
        return e2e_answer(command, score=90.0 if "core-e2e" in command else 89.0)

    # With no verdict of the unit's on this target, the unit's case runs here first.
    result = CheckRunner(workflow)._gate_call(check)(shell)
    assert len(seen) == 2 and "core-e2e-tep4" in seen[0] and "kv_fp8-e2e-tep4" in seen[1]
    assert '{"gsm8k": 90.0}' in seen[1]
    assert result.passed and "judged against core:e2e@tep4's score 90.00" in result.detail


def test_a_failing_dataset_fails_the_check_and_says_which(tmp_path):
    data = _load(tmp_path, _spec(tmp_path))
    workflow = _workflow(tmp_path, data)
    check = _contract(data)["core:e2e@tep4"]
    result = CheckRunner(workflow)._gate_call(check)(
        lambda command, env, timeout: e2e_answer(command, score=40.0, passed=False)
    )
    assert not result.passed and "gsm8k FAILED (40" in result.detail
    assert result.floor == 81.7 and "accuracy_core" in result.floor_rule


def test_an_explicit_corpus_does_not_bind_an_unused_missing_default(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import datasets

    spec = _spec(tmp_path)
    spec["accuracy"]["dataset_path"] = str(tmp_path / "missing")
    spec["verification"] = {"core": {"e2e": {"evaluator_kwargs": {"dataset_path": "/other/gsm8k"}}}}
    data = _load(tmp_path, spec)
    workflow = _workflow(tmp_path, data)
    check = _contract(data)["core:e2e@tep4"]
    assert not datasets.benchmarks(data)
    result = CheckRunner(workflow)._gate_call(check)(lambda cmd, *_: e2e_answer(cmd))
    assert result.passed, result.detail


def test_a_check_with_no_result_lines_says_what_pytest_said(tmp_path):
    data = _load(tmp_path, _spec(tmp_path))
    workflow = _workflow(tmp_path, data)
    check = _contract(data)["core:e2e@tep4"]
    result = CheckRunner(workflow)._gate_call(check)(
        lambda command, env, timeout: CommandResult(returncode=4, stdout="ERROR collecting")
    )
    assert not result.passed and "the e2e test exited 4" in result.detail


# ----------------------------------------------------------------------------- pytest tests


def _report(workdir: Path, test: str, unit: str, member: str) -> Path:
    stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in test)
    return workdir / f"{stem}.{unit}.{member}.run.xml"


def test_a_whole_model_test_is_handed_its_members_configuration(tmp_path):
    data = _load(tmp_path, _spec(tmp_path, _tests()))
    test = _test(data, "core", "long_ctx")
    work = tmp_path / "gate"
    seen = []

    def runner(command, env, timeout):
        seen.append((command, timeout))
        _report(work, "long_ctx", "core", "tep4").write_text(PASS)
        return CommandResult(returncode=0)

    result = user_tests.run_user_test(
        _environment(),
        task_data=data,
        test=test,
        workdir=work,
        runner=runner,
        member="tep4",
        features=[],
    )
    assert result.passed, result.detail
    command, timeout = seen[0]
    assert (
        "test_a.py::TestA::test_long[tep4]" in command
        and timeout == verification_mod.DEFAULT_TIMEOUT_S
    )
    for name in verification_mod.HANDOVER_ENV:
        assert name in command
    options = yaml.safe_load(next(work.glob("test.long_ctx.core.tep4.llm_api.yaml")).read_text())
    assert options["tensor_parallel_size"] == 4 and options["moe_expert_parallel_size"] == 4
    assert options["modeling_v2"] == "require" and "model" not in options


def test_a_module_test_is_handed_its_feature_only(tmp_path):
    data = _load(tmp_path, _spec(tmp_path, _tests()))
    test = _test(data, "core", "routing")
    work = tmp_path / "gate"

    def runner(command, env, timeout):
        assert "MV2FLOW_FEATURE" in command and "MV2FLOW_LLM_OPTIONS" not in command
        _report(work, "routing", "core", "tp2").write_text(PASS)
        return CommandResult(returncode=0)

    result = user_tests.run_user_test(
        _environment(2),
        task_data=data,
        test=test,
        workdir=work,
        runner=runner,
        member="tp2",
    )
    assert result.passed, result.detail


@pytest.mark.parametrize(
    "xml, code, says",
    [
        (
            '<testsuite><testcase name="t"><skipped message="needs 4 GPUs"/></testcase></testsuite>',
            0,
            "skipped",
        ),
        ("<testsuite></testsuite>", 0, "selected no test"),
        (PASS, 3, "exited 3"),
        (None, 0, "no test report"),
    ],
)
def test_a_pytest_test_that_tested_nothing_fails(tmp_path, xml, code, says):
    data = _load(tmp_path, _spec(tmp_path, _tests()))
    test = _test(data, "core", "routing")
    work = tmp_path / "gate"

    def runner(command, env, timeout):
        if xml is not None:
            _report(work, "routing", "core", "tp2").write_text(xml)
        return CommandResult(returncode=code)

    result = user_tests.run_user_test(
        _environment(2),
        task_data=data,
        test=test,
        workdir=work,
        runner=runner,
        member="tp2",
    )
    assert not result.passed and says in result.detail


def test_every_node_of_a_test_runs_and_each_must_pass(tmp_path):
    tests = _tests()
    tests["core"]["routing"]["pytest"] = [ROUTING, "tests/x/test_c.py"]
    data = _load(tmp_path, _spec(tmp_path, tests))
    test = _test(data, "core", "routing")
    work = tmp_path / "gate"
    ran = []

    def runner(command, env, timeout):
        part = len(ran)
        ran.append(command)
        xml = (
            PASS if part == 0 else "<testsuite><testcase name='t'><failure/></testcase></testsuite>"
        )
        _report(work, "routing", f"core.part{part}", "tp2").write_text(xml)
        return CommandResult(returncode=0)

    result = user_tests.run_user_test(
        _environment(2),
        task_data=data,
        test=test,
        workdir=work,
        runner=runner,
        member="tp2",
    )
    assert len(ran) == 2 and not result.passed and "2/2 pytest jobs" in result.detail


def test_rank_hook_records_the_constructed_model_and_rejects_siblings_and_missing_ranks(tmp_path):
    import os
    import subprocess
    import sys

    from agent_flow.workflows.trtllm_modeling_v2.checks import check_runtime

    package = tmp_path / "tensorrt_llm/executor"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package.parent / "__init__.py").touch()
    (package / "base_worker.py").write_text(
        "class BaseWorker:\n    def setup_engine(self): return 42\n"
    )
    models = check_runtime.observe_model_cores(tmp_path)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(check_runtime.RANK_HOOK_DIR), str(tmp_path))),
        check_runtime.MODEL_CORES_ENV: str(models),
    }
    script = """
from types import SimpleNamespace
from tensorrt_llm.executor.base_worker import BaseWorker
import sys
worker = BaseWorker()
cls = type('ModelCore', (), {'__module__':sys.argv[2] + '.modeling'})
engine = SimpleNamespace(model=SimpleNamespace(_orig_mod=cls()), mapping=SimpleNamespace(rank=int(sys.argv[1])))
worker.engine = SimpleNamespace(model_engine=engine)
assert worker.setup_engine() == 42
"""
    package_name = TARGET.replace("/", ".")

    def load_model(rank, name):
        subprocess.run(
            [sys.executable, "-c", script, str(rank), name], env=env, cwd=tmp_path, check=True
        )

    load_model(0, package_name)
    assert not check_runtime.check_model_cores(models, TARGET, 2)[0]
    load_model(1, package_name)
    assert check_runtime.check_model_cores(models, TARGET, 2)[0]
    load_model(0, package_name + "_sibling")
    passed, detail = check_runtime.check_model_cores(models, TARGET, 2)
    assert not passed and "_sibling.modeling.ModelCore" in detail


@pytest.mark.parametrize("suffix", ["", "_sibling"])
def test_the_check_runner_runs_a_pytest_test_as_its_check(tmp_path, suffix):
    data = _load(tmp_path, _spec(tmp_path, _tests()))
    workflow = _workflow(tmp_path, data)
    check = _contract(data)["core:long_ctx@tep4"]
    gates = workflow.workspace / "gates" / "core"

    def shell(command, env, timeout):
        assert "test_long[tep4]" in command and "MV2FLOW_MEMBER" in command
        assert "-s" in shlex.split(command)
        model_core_records(command, TARGET + suffix, 4)
        _report(gates, "long_ctx", "core", "tep4").write_text(PASS)
        return CommandResult(returncode=0)

    result = CheckRunner(workflow)._gate_call(check)(shell)
    assert result.name == "long_ctx" and result.passed == (not suffix), result.detail
    if suffix:
        assert TARGET.replace("/", ".") + suffix in result.detail


def test_dry_run_reports_the_selected_pytest_parameter_ids(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.checks.check_runtime import default_shell_runner
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import bootstrap

    node = "tests/x/test_b.py::test_routing"
    checks = {
        "core": {
            "routing": {
                "purpose": "select the requested architecture",
                "pytest": node,
                "devices": 1,
                "env": {"PYTEST_ADDOPTS": "-k 'not sm100'"},
            }
        }
    }
    data = _load(tmp_path, _spec(tmp_path, checks))
    repo = Path(data["trtllm_repo_path"])
    directory = repo / "tests/x"
    directory.mkdir(parents=True)
    (directory / "pytest.ini").write_text("[pytest]\n")
    (directory / "test_b.py").write_text(
        'import pytest\n@pytest.mark.parametrize("arch", ["sm100", "sm103"])\n'
        'def test_routing(arch):\n    raise AssertionError("test body executed")\n'
    )
    workflow = _workflow(tmp_path, data)
    workflow._shell_runner_override = default_shell_runner
    state = SimpleNamespace(
        environment=RunEnvironment(kind="local", python=sys.executable), world_size=4, notes=[]
    )
    from rich.console import Console

    bootstrap._preview_pytest(workflow, state, Console())
    assert state.notes == [f"core.routing@tp1: {node} selects {node}[sm103]"]


def test_what_a_test_reads_counts_as_a_check_input(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.run.workflow import gate_relevant

    data = _load(tmp_path, _spec(tmp_path, _tests()))
    repo = Path(data["trtllm_repo_path"])
    _tree(repo)
    # The current target's paths count even before generation. Another target's
    # uncommitted manifest in the same checkout does not affect this run.
    other = e2e.generated_paths(FAMILY, "other")[1]
    (repo / other).parent.mkdir(parents=True)
    (repo / other).write_text("cases: []")
    keep = _workflow(tmp_path, data)._gate_inputs(repo)
    assert not gate_relevant(other, keep=keep)
    # Under tests/, which no check reads otherwise: a change to one changes what a test measures.
    assert {"tests/x/test_a.py", "tests/x/test_b.py", e2e.RUNNER_MODULE} <= keep
    assert set(e2e.generated_paths(FAMILY, TARGET)) <= keep
    assert f"{e2e.REFERENCES_DIR}/gsm8k.yaml" in keep
    assert gate_relevant("tests/x/test_a.py", keep=keep)
    assert not gate_relevant("tests/x/test_other.py", keep=keep)


def test_the_gate_command_runs_one_check_by_hand(tmp_path, monkeypatch, capsys):
    import re

    from agent_flow.workflows.trtllm_modeling_v2.checks import gate_cli

    spec = _spec(tmp_path, _tests())
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    monkeypatch.setattr(gate_cli, "target_identity", lambda task_data: (FAMILY, TARGET))
    seen = []

    def fake_runner_for(executor, **kwargs):
        def run(command, env=None, timeout=0):
            seen.append(command)
            if "test_e2e" in command:
                return e2e_answer(command)
            model_core_records(command, TARGET, 4)
            report = re.search(r"--junitxml=([^\s']+)", command)
            Path(report.group(1)).write_text(PASS, encoding="utf-8")
            return CommandResult(returncode=0)

        return run

    monkeypatch.setattr(gate_cli, "shell_runner_for", fake_runner_for)
    common = [
        "--task",
        str(path),
        "--tree",
        str(tmp_path / "repo"),
        "--workdir",
        str(tmp_path / "w"),
    ]
    assert gate_cli.main(["long_ctx", "--member", "tep4", *common]) == 0
    assert "test_long[tep4]" in seen[-1] and "MV2FLOW_LLM_OPTIONS" in seen[-1]
    assert gate_cli.main(["routing", *common]) == 0
    assert "MV2FLOW_LLM_OPTIONS" not in seen[-1]
    # The e2e test needs the generated file in the tree measured.
    assert gate_cli.main(["e2e", *common]) == 2
    assert "the run writes the target's e2e test" in capsys.readouterr().err
    e2e.write_generated(tmp_path / "repo", FAMILY, TARGET, {"version": 1, "cases": []})
    assert gate_cli.main(["e2e", "--reference", "gsm8k=80", *common]) == 0
    assert "core-e2e-tep4" in seen[-1] and json.dumps({"gsm8k": 80.0}) in seen[-1]
    # A debugging run's cut of the check: the boot prompts alone.
    assert gate_cli.main(["e2e", "--datasets", "generate", *common]) == 0
    assert f"{e2e.DATASETS_ENV}=generate" in seen[-1]
    assert gate_cli.main(["e2e", "--datasets", "mmlu", *common]) == 2
    assert "--datasets mmlu: core's e2e runs ['generate', 'gsm8k']" in capsys.readouterr().err
    assert gate_cli.main(["nope", *common]) == 2
    assert "core has no test 'nope'" in capsys.readouterr().err


def test_the_run_metrics_name_each_check_by_its_test(tmp_path):
    from types import SimpleNamespace

    from agent_flow.workflows.trtllm_modeling_v2.run.records import metrics
    from agent_flow.workflows.trtllm_modeling_v2.run.validation import contract

    status = contract.ContractStatus.load(tmp_path)
    for name, member, passed in (
        ("e2e", "tep4", True),
        ("e2e", "tep4", False),
        ("long_ctx.v2", "tp1", True),
        ("serve_one_rank", "unified", True),
    ):
        result = SimpleNamespace(
            name=name, member=member, passed=passed, detail="", duration_s=900.0
        )
        status.record("core", result)

    checks = metrics.collect(tmp_path)["checks"]
    assert sorted(checks) == ["e2e", "long_ctx.v2", "serve_one_rank"]
    assert checks["e2e"]["runs"] == 2 and checks["e2e"]["failed"] == 1
    # A member's width is its devices; one where the member does not say.
    assert checks["e2e"]["gpu_hours"] == 2.0
    assert checks["long_ctx.v2"]["gpu_hours"] == 0.25
    assert checks["serve_one_rank"]["gpu_hours"] == 0.25


def test_the_run_metrics_say_what_the_gpus_ran_besides_the_checks(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.run.records import metrics

    def job(owner, duration, *, devices=("0",), rc=0, submitted="2026-11-22T15:00:00Z"):
        return {
            "owner": owner,
            "duration_s": duration,
            "devices": list(devices),
            "rc": rc,
            "submitted": submitted,
            "started": "2026-11-22T15:02:00Z",
        }

    records = [
        job("gate", 3600),
        job("gate-e2e", 1800, devices=("0", "1")),
        job("", 360, rc=1),
        job("", 360),
        job("preflight-cpu", 10),
        job("", 3600, submitted="2026-11-22T13:00:00Z"),  # another run's, before this one opened
    ]
    since = metrics._epoch("2026-11-22T14:00:00Z")
    assert metrics.gpu_jobs(records, since) == {
        "checks": {"jobs": 1, "failed": 0, "gpu_hours": 1.0},
        "flow_other": {"jobs": 1, "failed": 0, "gpu_hours": 0.003},
        "worker": {"jobs": 2, "failed": 1, "gpu_hours": 0.2},
        "worker_gates": {"jobs": 1, "failed": 0, "gpu_hours": 1.0},
        "longest_wait_min": 2.0,
    }
    # A local run has no spool: nothing is said.
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "task.yaml").write_text(yaml.safe_dump({"environment": {"kind": "local"}}))
    assert metrics._gpu_jobs(workspace, None) == {}
    spool = tmp_path / "spool"
    (spool / "done").mkdir(parents=True)
    (spool / "done" / "a.json").write_text(json.dumps(job("", 360)))
    (workspace / "task.yaml").write_text(
        yaml.safe_dump({"environment": {"kind": "session_spool", "spool": str(spool)}})
    )
    assert metrics._gpu_jobs(workspace, None)["worker"]["jobs"] == 1


def test_a_failed_pytest_check_quotes_pytests_own_reason(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.checks import pytest_node

    data = _load(tmp_path, _spec(tmp_path))
    workflow = _workflow(tmp_path, data)
    check = _contract(data)["core:e2e@tep4"]
    output = (
        "E       NoTarget: qwen3 is routed but its forward is not assembled yet\n"
        "=========================== short test summary info ============================\n"
        "FAILED accuracy/modeling_v2/q/t/test_e2e.py::TestX::test_e2e[core-e2e-tep4] - "
        "NoTarget: qwen3 is routed but its forward is not assembled yet\n"
    )
    seen = []

    def shell(command, env, timeout):
        seen.append(command)
        return CommandResult(returncode=1, stdout=output, stderr="Traceback ...\n" * 50)

    result = CheckRunner(workflow)._gate_call(check)(shell)
    assert "-rsfE" in seen[0]
    assert not result.passed
    assert result.detail.startswith("the e2e test exited 1: FAILED ")
    assert "forward is not assembled yet" in result.detail
    assert pytest_node.failure_summary("1 passed in 2s\n") == ""


def test_a_check_reads_its_own_results_not_a_workers_run_of_the_same_test(tmp_path, monkeypatch):
    from itertools import count

    from agent_flow.workflows.trtllm_modeling_v2.checks import pytest_node

    tokens = count()
    monkeypatch.setattr(pytest_node, "run_token", lambda: f"t{next(tokens)}")
    data = _load(tmp_path, _spec(tmp_path))
    test = _test(data, "core", "e2e")
    work = tmp_path / "gates" / "core"
    node = e2e.node_id(FAMILY, TARGET, "core", "e2e", "tep4")

    def run(runner):
        return e2e.run_e2e(
            _environment(), task_data=data, test=test, member="tep4", node=node,
            workdir=work, runner=runner,
        )  # fmt: skip

    # A worker's run of the benchmark alone, in the same directory, leaves its lines behind.
    worker, _ = run(lambda command, env, timeout: e2e_answer(command, score=89.4))
    assert worker.measured == 89.4
    # The run's own check fails before any dataset ran: it reports no score of anyone's.
    check, lines = run(
        lambda command, env, timeout: CommandResult(returncode=1, stdout="FAILED x - NoTarget\n")
    )
    assert not check.passed and lines == [] and check.measured is None
    assert "NoTarget" in check.detail and "89.4" not in check.detail


# ----------------------------------------------------------------------------- landing budget


def test_reference_timings_only_cover_datasets_with_an_estimate():
    assert set(verification_mod.DATASET_REF_MINUTES) <= set(verification_mod.DATASETS)
    assert all(m > 0 for m in verification_mod.DATASET_REF_MINUTES.values())
    assert verification_mod.HEAVY_DATASETS <= set(verification_mod.BENCHMARKS)
    assert verification_mod.LONG_OUTPUT_BENCHMARKS <= verification_mod.HEAVY_DATASETS


def test_estimate_run_minutes_scales_thinking_without_double_counting_long_cot():
    gsm = verification_mod.Test(
        name="e2e",
        feature="core",
        purpose="p",
        runner=verification_mod.RUN_DATASETS,
        datasets=("generate", "gsm8k"),
    )
    gpqa = verification_mod.Test(
        name="gpqa",
        feature="core",
        purpose="p",
        runner=verification_mod.RUN_DATASETS,
        datasets=("gpqa_diamond",),
    )
    serve_test = verification_mod.Test(
        name="serve",
        feature="core",
        purpose="p",
        runner=verification_mod.RUN_SERVE,
        datasets=("generate",),
    )
    pytest_test = verification_mod.Test(
        name="routing",
        feature="core",
        purpose="p",
        runner=verification_mod.RUN_PYTEST,
        nodes=(ROUTING,),
        devices=1,
    )
    thinking = {"chat_template_kwargs": {"enable_thinking": True}}
    no_thinking = {"chat_template_kwargs": {"enable_thinking": False}}

    inferencex = replace(gsm, datasets=("generate", "gsm8k_inferencex"))
    assert verification_mod.estimate_run_minutes(inferencex, evaluator_kwargs=thinking) is None
    assert verification_mod.estimate_run_minutes(gsm) == 6.5
    assert verification_mod.estimate_run_minutes(gsm, evaluator_kwargs=no_thinking) == 6.5
    assert verification_mod.estimate_run_minutes(gsm, evaluator_kwargs=thinking) == 30.5
    # gpqa_diamond already budgets 32k output tokens; thinking does not multiply it again.
    assert verification_mod.estimate_run_minutes(gpqa, evaluator_kwargs=thinking) == 32.0
    assert verification_mod.estimate_run_minutes(serve_test) == 0.5
    assert verification_mod.estimate_run_minutes(pytest_test) is None


def test_landing_budget_summarizes_stages_and_warns_on_heavy_or_over_budget(tmp_path):
    # Lean landing: 2 e2e (generate+gsm8k = 6.5m each) + 1 pytest (unestimated); 2 delivery checks.
    data = _load(tmp_path, _spec(tmp_path, _tests()))
    contract = contract_mod.compile_contract(data, world_size=4)
    budget = contract_mod.landing_budget(data, contract, world_size=4)
    assert budget.landing_checks == 3
    assert budget.delivery_checks == 2
    assert budget.estimated_minutes == 13.0
    assert budget.unestimated_checks == 1
    assert budget.warnings == ()
    assert "3 landing (~13 min est. run time" in budget.summary_line()
    assert "+ 1 unestimated" in budget.summary_line()
    assert "2 delivery" in budget.summary_line()

    # Adding gpqa_diamond at landing on both members triggers the heavy-benchmark warning
    # without emitting a noisy total-time budget warning.
    heavy_tests = {
        "core": {
            "reasoning": {
                "purpose": "hard science reasoning holds",
                "datasets": ["gpqa_diamond"],
                "members": "all",
            }
        }
    }
    heavy_data = _load(tmp_path, _spec(tmp_path, heavy_tests))
    heavy_contract = contract_mod.compile_contract(heavy_data, world_size=4)
    heavy_budget = contract_mod.landing_budget(heavy_data, heavy_contract, world_size=4)
    assert heavy_budget.estimated_minutes == 77.0
    assert any(
        "heavy benchmark(s) at landing" in w and "gpqa_diamond" in w for w in heavy_budget.warnings
    )
    assert not any("landing budget" in w for w in heavy_budget.warnings)

    # Moving it to delivery clears the warning and drops it from the landing estimate.
    heavy_tests["core"]["reasoning"]["stage"] = "delivery"
    moved_data = _load(tmp_path, _spec(tmp_path, heavy_tests))
    moved_contract = contract_mod.compile_contract(moved_data, world_size=4)
    moved_budget = contract_mod.landing_budget(moved_data, moved_contract, world_size=4)
    assert moved_budget.estimated_minutes == 13.0
    assert moved_budget.delivery_checks == 2
    assert moved_budget.warnings == ()


def test_landing_budget_warns_on_thinking_mode_and_skips_answered_checks(tmp_path):
    # A subset check answered by core:e2e is not double-counted; enable_thinking warns & scales.
    spec = _spec(
        tmp_path,
        {
            "core": {
                "dup_gsm8k": {
                    "purpose": "same gsm8k measurement as e2e",
                    "datasets": ["gsm8k"],
                    "members": "tep4",
                }
            }
        },
    )
    spec["accuracy"]["evaluator_kwargs"] = {"chat_template_kwargs": {"enable_thinking": True}}
    data = _load(tmp_path, spec)
    contract = contract_mod.compile_contract(data, world_size=4)
    checks = {c.key: c for c in contract.checks}
    assert checks["core:dup_gsm8k@tep4"].answered_by == "core:e2e@tep4"

    budget = contract_mod.landing_budget(data, contract, world_size=4)
    # Two e2e checks × (0.5 + 6.0 * 5) = 61.0 min; dup_gsm8k is answered_by and not double-counted.
    assert budget.estimated_minutes == 61.0
    assert any("enable_thinking: true" in w for w in budget.warnings)
    assert not any("landing budget" in w for w in budget.warnings)


def test_landing_budget_counts_a_check_whose_answer_runs_only_at_delivery(tmp_path):
    dup = {"purpose": "same gsm8k measurement as e2e", "datasets": ["gsm8k"], "members": "tep4"}
    data = _load(tmp_path, _spec(tmp_path, {"core": {"e2e": {"stage": "delivery"}}}))
    without = contract_mod.landing_budget(
        data, contract_mod.compile_contract(data, world_size=4), world_size=4
    )
    data = _load(
        tmp_path, _spec(tmp_path, {"core": {"e2e": {"stage": "delivery"}, "dup_gsm8k": dup}})
    )
    contract = contract_mod.compile_contract(data, world_size=4)
    checks = {c.key: c for c in contract.checks}
    assert checks["core:dup_gsm8k@tep4"].answered_by == "core:e2e@tep4"
    assert checks["core:e2e@tep4"].stage == "delivery"
    # The delivery answer does not run at landing, so the landing check runs itself.
    budget = contract_mod.landing_budget(data, contract, world_size=4)
    gsm8k = verification_mod.estimate_run_minutes(_test(data, "core", "dup_gsm8k"))
    assert gsm8k and budget.estimated_minutes == without.estimated_minutes + gsm8k


def test_bootstrap_prints_and_journals_landing_budget(tmp_path):
    from rich.console import Console

    from agent_flow.workflows.trtllm_modeling_v2.run.startup import bootstrap

    tests = {
        "core": {
            "reasoning": {
                "purpose": "hard science reasoning holds",
                "datasets": ["gpqa_diamond"],
                "members": "tep4",
            }
        }
    }
    data = _load(tmp_path, _spec(tmp_path, tests))
    workflow = _workflow(tmp_path, data)
    workflow._gate_env = lambda: _environment(world_size=4)
    sections: list[tuple[str, str]] = []
    workflow.journal = SimpleNamespace(section=lambda title, body: sections.append((title, body)))
    console = Console(record=True, width=200)

    bootstrap._write_contract(workflow, console)

    printed = console.export_text()
    assert "3 landing (~45 min est. run time" in printed
    assert "heavy benchmark(s) at landing" in printed
    contract_section = next(body for title, body in sections if title.startswith("contract:"))
    assert "stages: 3 landing" in contract_section
    assert "- warning: heavy benchmark(s) at landing" in contract_section


def test_standalone_checkout_and_missing_tree_runner_are_distinct(tmp_path: Path) -> None:
    with pytest.raises(pytest.skip.Exception, match="standalone"):
        _tree_runner(tmp_path)
    (tmp_path / "tensorrt_llm").mkdir()
    with pytest.raises(AssertionError, match="missing its E2E runner"):
        _tree_runner(tmp_path)


@pytest.mark.parametrize(
    "score_lines", [[], [{"kind": "benchmark", "dataset": "gsm8k", "score": None, "passed": True}]]
)
def test_official_e2e_requires_every_score_even_if_pytest_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score_lines: list[dict],
) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.checks import check_config
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import e2e_tests

    monkeypatch.setenv(e2e.DATASETS_ENV, "generate")
    spec = _spec(tmp_path, members=["tp1"])
    inherited = {
        e2e.DATASETS_ENV: "generate",
        e2e.REFERENCES_ENV: '{"gsm8k":1}',
        "INTEGRATION_TEST": "1",
        "TRTLLM_ACCURACY_NO_REFERENCE": "1",
    }
    spec["environment"]["env"].update(inherited)
    spec["variants"] = {"compact": {"env": {**inherited, "ENGINE_FLAG": "variant"}}}
    spec["verification"] = {
        "compact": {
            "e2e": {
                "env": {"ENGINE_FLAG": "test", "ENGINE_LOCAL": "1"},
                "datasets": ["generate", "gsm8k", "mmlu"],
                "extra_checks": ["shared"],
            }
        }
    }
    _hooks(Path(spec["trtllm_repo_path"]))
    data = _load(tmp_path, spec)
    workflow = _workflow(tmp_path, data)
    case = next(c for c in e2e_tests.cases(workflow)["cases"] if c["feature"] == "compact")
    assert case["env"] == {"ENGINE_FLAG": "test", "ENGINE_LOCAL": "1"}
    parsed = _tree_runner().parse_cases(e2e.build_cases(data, "org/m", [case]))[0]
    assert parsed["env"] == case["env"]

    test = _test(data, "compact", "e2e")
    effective = check_config.variant_spec(data, "compact", world_size=1)
    seen: list[str] = []

    def shell(command, _env, _timeout):
        flags = dict(token.split("=", 1) for token in shlex.split(command) if "=" in token)
        assert flags["INTEGRATION_TEST"] == flags["TRTLLM_ACCURACY_NO_REFERENCE"] == "0"
        assert flags[e2e.REFERENCES_ENV] == ""
        seen.append(flags[e2e.DATASETS_ENV])
        response = e2e_answer(command)
        lines = [{"kind": "generate", "dataset": "generate", "passed": True}, *score_lines]
        Path(flags[e2e.RESULTS_ENV]).write_text("".join(json.dumps(line) + "\n" for line in lines))
        return response

    def run(only=()):
        return e2e.run_e2e(
            RunEnvironment(
                kind="local", python="python3", world_size=1, env=effective["environment"]["env"]
            ),
            task_data=effective,
            test=test,
            member="tp1",
            node=e2e.node_id(FAMILY, TARGET, "compact", "e2e", "tp1"),
            workdir=tmp_path / "evidence",
            runner=shell,
            datasets=only,
        )[0]

    official = run()
    assert not official.passed and official.measured is None
    assert "no result for gsm8k, mmlu, shared" in official.detail
    assert run(("generate",)).passed
    assert seen == ["", "generate"]


def test_contract_rejects_incomplete_persisted_benchmark_scores(tmp_path: Path) -> None:
    data = _load(
        tmp_path,
        _spec(tmp_path, {"core": {"e2e": {"datasets": ["gsm8k", "mmlu"]}}}, members=["tp1"]),
    )
    contract = contract_mod.compile_contract(data, 1)
    check = next(c for c in contract.required() if c.scores)
    status = contract_mod.ContractStatus.load(tmp_path)
    for measured, scores, complete in (
        (None, {}, False),
        (90.0, {"gsm8k": 90.0}, False),
        (90.0, {"gsm8k": 90.0, "mmlu": 0.0}, True),
    ):
        result = SimpleNamespace(
            name=check.gate,
            member=check.member,
            passed=True,
            detail="ok",
            measured=measured,
            benchmark_scores=scores,
        )
        status.record(check.unit, result, marker="tree", inputs=check.inputs)
        persisted = contract_mod.ContractStatus.load(tmp_path)
        assert (check in contract_mod.evaluate(contract, persisted).passed) == complete
        assert contract_mod.confirmed(contract, persisted, "tree") == complete

    single = contract_mod.compile_contract(_load(tmp_path, _spec(tmp_path, members=["tp1"])), 1)
    for named, complete in (({}, True), ({"mmlu": 90.0}, False), ({"gsm8k": 90.0}, True)):
        result.benchmark_scores = named
        status.record(check.unit, result, marker="tree", inputs=single.required()[0].inputs)
        assert contract_mod.evaluate(single, status).holds == complete
        assert contract_mod.confirmed(single, status, "tree") == complete


def test_smoke_needs_no_rows_but_a_changed_relative_benchmark_needs_its_own(tmp_path: Path) -> None:
    spec = _spec(tmp_path, profile="smoke", members=["tp1"])
    repo = Path(spec["trtllm_repo_path"])
    _row(repo, "gsm8k", 80, model="other/model")
    assert preflight.check_accuracy_anchors(_load(tmp_path, spec)) == []
    del spec["profile"]
    _row(repo, "gsm8k", 80)
    _row(repo, "mmlu", 73)
    spec["variants"] = {
        "half": {
            "llm_api_options": {"dtype": "float16"},
            "accuracy": {"anchor": "relative", "discriminators": {"dtype": "float16"}},
        }
    }
    spec["verification"] = {"half": {"e2e": {"datasets": ["mmlu"]}}}
    data = _load(tmp_path, spec)
    assert not _contract(data)["half:e2e@tp1"].after
    with pytest.raises(preflight.PreflightError, match="unit .half.") as error:
        preflight.check_accuracy_anchors(data)
    assert "mmlu" in str(error.value) and "float16" in str(error.value)


def test_delivery_checks_relative_mtp_row_used_by_standalone_case(tmp_path: Path) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.checks import delivery
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import e2e_tests

    spec = _spec(tmp_path, features=["mtp"], members=["tp1"])
    spec["variants"] = {
        "mtp_h20": {
            "unit": "mtp",
            "env": {"ENGINE_MODE": "h20"},
            "accuracy": {"anchor": "relative", "discriminators": {"extra_acc_spec": "h20"}},
        }
    }
    data = _load(tmp_path, spec)
    repo = Path(data["trtllm_repo_path"])
    table = repo / e2e.REFERENCES_DIR / "gsm8k.yaml"
    table.parent.mkdir(parents=True)
    rows = [{"accuracy": 80.0}, {"accuracy": 79.0, "spec_dec_algo": "MTP"}]
    model = spec["accuracy"]["model_key"]
    table.write_text(yaml.safe_dump({model: rows}))
    assert _contract(data)["mtp_h20:e2e@tp1"].after == "mtp:e2e@tp1"
    preflight.check_accuracy_anchors(data)
    case = next(
        c
        for c in _tree_runner().parse_cases(e2e_tests.cases(_workflow(tmp_path, data)))
        if c["feature"] == "mtp_h20" and c["test"] == "e2e"
    )
    bench = next(b for b in case["datasets"] if b["kind"] == "benchmark")
    assert bench["extra_acc_spec"] == "h20"

    def deliver():
        return delivery.check_accuracy_reference(repo, None, model, task_data=data)[0]

    checked = deliver()
    assert not checked.passed and "mtp_h20:gsm8k" in checked.detail and "h20" in checked.detail
    rows.append({"accuracy": 78.0, "spec_dec_algo": "MTP", "extra_acc_spec": "h20"})
    table.write_text(yaml.safe_dump({model: rows}))
    assert deliver().passed


@pytest.mark.parametrize("external", [False, True])
def test_custom_reference_reaches_generated_case(tmp_path: Path, external: bool) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.checks import delivery
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import e2e_tests

    spec = _spec(tmp_path, members=["tp1"])
    repo = Path(spec["trtllm_repo_path"])
    _row(repo, "gsm8k", 89.196)
    path = (tmp_path if external else repo) / "custom.yaml"
    model = spec["accuracy"]["model_key"]
    row = {"accuracy": 81.092, "threshold": 79.1, "num_samples": 122}
    path.write_text(yaml.safe_dump({model: [row]}))
    spec["accuracy"]["reference_yaml"] = str(path) if external else path.name
    data = _load(tmp_path, spec)
    wf = _workflow(tmp_path, data)
    assert "81.092" in preflight.check_accuracy_anchors(data)[0]
    checked = delivery.check_accuracy_reference(repo, None, model, task_data=data)[0]
    assert checked.passed and "81.092" in checked.detail
    case = next(c for c in _tree_runner().parse_cases(e2e_tests.cases(wf)) if c["test"] == "e2e")
    benchmark = next(x for x in case["datasets"] if x["kind"] == "benchmark")
    if external:
        assert benchmark["reference_entry"] == row
    else:
        assert benchmark["reference_yaml"] == "custom.yaml"


@pytest.mark.parametrize("bad_row", [{}, {"accuracy": None}])
def test_invalid_reference_score_has_a_gate_diagnostic(tmp_path: Path, bad_row: dict) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.checks import delivery

    spec = _spec(tmp_path, {"core": {"e2e": {"datasets": ["gsm8k", "mmlu"]}}})
    repo = Path(spec["trtllm_repo_path"])
    _row(repo, "gsm8k", 80)
    table = repo / e2e.REFERENCES_DIR / "mmlu.yaml"
    table.write_text(yaml.safe_dump({spec["accuracy"]["model_key"]: [bad_row]}))
    with pytest.raises(preflight.PreflightError, match="unit .core.") as error:
        preflight.check_accuracy_anchors(spec)
    assert str(table) in str(error.value)
    result = delivery.check_accuracy_reference(repo, None, "", task_data=spec)[0]
    assert not result.passed and "core:mmlu" in result.detail


def test_relative_protocol_and_persisted_anchor_follow_effective_kwargs(tmp_path: Path) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import e2e_tests
    from agent_flow.workflows.trtllm_modeling_v2.run.validation import anchors

    opts = {"num_fewshot": 0}
    spec = _spec(tmp_path, members=["tp1"])
    spec["accuracy"]["evaluator_kwargs"] = opts
    spec["variants"] = {
        "compact": {"llm_api_options": {"max_batch_size": 1}, "accuracy": {"evaluator_kwargs": {}}}
    }
    spec["verification"] = {name: {"e2e": {"datasets": ["mmlu"]}} for name in ("core", "compact")}
    data = _load(tmp_path, spec)
    wf = _workflow(tmp_path, data)
    assert not _contract(data)["compact:e2e@tp1"].after
    cases = e2e_tests.cases(wf)["cases"]
    protocols = {
        c["feature"]: c["datasets"][0]["evaluator_kwargs"] for c in cases if c["test"] == "e2e"
    }
    assert protocols == {"core": opts, "compact": {}}
    key = ("core", "e2e[mmlu]", "tp1")
    assert anchors.record(wf.workspace, *key, 81.0, "tree1", protocol=opts)
    assert anchors.measured(wf.workspace, *key, protocol={}) is None
    assert anchors.measured(wf.workspace, *key, protocol=opts).score == 81.0


def test_gate_cli_measures_base_without_variant_only_dataset_filter(tmp_path: Path) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.checks import check_config, gate_cli

    spec = _spec(tmp_path, members=["tp1"])
    spec["variants"] = {"compact": {"llm_api_options": {"max_batch_size": 1}}}
    spec["verification"] = {"compact": {"e2e": {"datasets": ["gsm8k", "mmlu"]}}}
    data = _load(tmp_path, spec)
    path, _ = e2e.generated_paths(FAMILY, TARGET)
    test_path = Path(data["trtllm_repo_path"]) / path
    test_path.parent.mkdir(parents=True)
    test_path.write_text(e2e.render_test(TARGET))
    seen = []

    def shell(command, _env, _timeout):
        response = e2e_answer(command)
        flags = dict(token.split("=", 1) for token in shlex.split(command) if "=" in token)
        seen.append(flags[e2e.DATASETS_ENV])
        if "mmlu" in seen[-1]:
            with Path(flags[e2e.RESULTS_ENV]).open("a") as stream:
                stream.write(
                    json.dumps(
                        {"kind": "benchmark", "dataset": "mmlu", "score": 80, "passed": True}
                    )
                    + "\n"
                )
        return response

    args = SimpleNamespace(
        task=tmp_path / "task.yaml",
        workdir=tmp_path / "work",
        timeout=None,
        reference=[],
        datasets="gsm8k,mmlu",
    )
    run = gate_cli.Run(
        args=args,
        declared=data,
        environment=_environment(1),
        runner=shell,
        family=FAMILY,
        target_rel=TARGET,
        world=1,
    )
    result = run.check(
        _test(data, "compact", "e2e"),
        check_config.variant_spec(data, "compact", world_size=1),
        "tp1",
        [],
    )
    assert result.passed, result.detail
    assert seen == ["", "gsm8k,mmlu"]


def test_equal_or_reordered_extra_checks_run_their_own_cases(tmp_path: Path) -> None:
    spec = _spec(tmp_path, members=["tp1"])
    spec["verification"] = {
        "core": {
            name: {"purpose": name, "datasets": datasets, "extra_checks": ["ordered"]}
            for name, datasets in (
                ("first", ["gsm8k", "generate"]),
                ("second", ["generate", "gsm8k"]),
                ("third", ["gsm8k", "generate"]),
            )
        }
    }
    checks = _contract(_load(tmp_path, spec))
    assert all(not checks[f"core:{name}@tp1"].answered_by for name in ("first", "second", "third"))


def test_an_acceptance_test_that_scores_no_benchmark_stages_the_default_one(tmp_path: Path) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import datasets

    off = {"e2e": {"enabled": False}}
    tests = {"core": dict(off), "mtp": dict(off)}
    data = _load(tmp_path, _spec(tmp_path, tests, features=["mtp"]))
    assert datasets.benchmarks(data) == []
    tests["mtp"]["accept"] = {"purpose": "drafts are accepted", "datasets": ["acceptance"]}
    data = _load(tmp_path, _spec(tmp_path, tests, features=["mtp"]))
    # Its workload is drawn from the default benchmark's dataset, so that one is staged.
    assert datasets.benchmarks(data) == [verification_mod.DEFAULT_BENCHMARK]
    tests["mtp"]["accept"]["datasets"] = ["mmlu", "acceptance"]
    data = _load(tmp_path, _spec(tmp_path, tests, features=["mtp"]))
    assert datasets.benchmarks(data) == [verification_mod.DEFAULT_BENCHMARK]
    data["accuracy"]["acceptance"] = {"prompts": ["Count to ten."]}
    assert not datasets.benchmarks(data)


def test_same_basename_model_roots_stage_separately(tmp_path: Path) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import datasets

    staged = tmp_path / "staged"
    staged.mkdir()
    roots = []
    for side in ("A", "B"):
        source = tmp_path / side / "model"
        source.mkdir(parents=True)
        (source / "weights").write_text(side)
        create = datasets.models_root(tmp_path / "ws", str(source), "gsm8k", str(staged))
        assert Path(create, "weights").read_text() == side
        assert Path(create, datasets.DIRNAME, datasets.KNOWN["gsm8k"]).resolve() == staged
        assert datasets.models_root(tmp_path / "ws", str(source), "gsm8k", str(staged)) == create
        roots.append(create)
    assert roots[0] != roots[1]


def test_only_required_serve_confirms_this_tree(tmp_path: Path) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.checks.serve import ServeSpec

    spec = _spec(tmp_path, members=["tp1"], profile={"default": "standard", "core": "certified"})
    assert ServeSpec.from_task(spec, "core").enabled
    assert not ServeSpec.from_task(spec, "mtp").enabled
    spec["verification"] = {"core": {"e2e": {"enabled": False}}}
    contract = contract_mod.compile_contract(_load(tmp_path, spec), 1)
    assert contract.confirm == "core:serve@tp1"
    status = contract_mod.ContractStatus.load(tmp_path)
    result = SimpleNamespace(name="serve", member="tp1", passed=True, detail="ok")
    check = contract.required()[0]
    status.record("core", result, marker="old", inputs=check.inputs)
    assert not contract_mod.confirmed(contract, status, "new")
    # A legacy pass without the spec fingerprint cannot confirm which model the server used.
    status.record("core", result, marker="new")
    assert not contract_mod.confirmed(contract, status, "new")
    status.record("core", result, marker="new", inputs=check.inputs)
    assert contract_mod.confirmed(contract, status, "new")
    status.record("core", result, inputs=check.inputs)
    assert not contract_mod.confirmed(contract, status, "")


def test_compiled_module_scope_rejects_member_and_keeps_expanded_pytest_paths(
    tmp_path: Path,
) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.run.workflow import gate_inputs

    node = "tests/{feature}/test_{member}.py::test_run[{member}]"
    spec = _spec(
        tmp_path, {"core": {"e2e": {"purpose": "run it", "pytest": node}}}, profile="smoke"
    )
    with pytest.raises(task_schema.TaskSchemaError, match="member.*without 'members'"):
        contract_mod.run_tests(_load(tmp_path, spec), 4)
    spec["verification"]["core"]["e2e"]["members"] = "all"
    data = _load(tmp_path, spec)
    checked = _test(data, "core", "e2e")
    retained = gate_inputs(data, data["trtllm_repo_path"])
    for member in ("tep4", "dep4"):
        file = checked.node_ids(member)[0].partition("::")[0]
        assert file == f"tests/core/test_{member}.py" and file in retained
    del data["members"]
    default_members = task_schema.members_for(data, "core", 8)
    retained = gate_inputs(data, data["trtllm_repo_path"], world_size=8)
    assert all(f"tests/core/test_{member}.py" in retained for member in default_members)


def test_variant_dry_run_renders_options_without_writing(tmp_path: Path) -> None:
    from rich.console import Console

    from agent_flow.workflows.trtllm_modeling_v2.run.startup import e2e_tests

    spec = _spec(
        tmp_path,
        features=["mtp"],
        variants={
            "compact": {
                "unit": "mtp",
                "llm_api_options": {
                    "max_batch_size": 12,
                    "speculative_config": {"num_nextn_predict_layers": 2},
                },
            }
        },
    )
    wf = _workflow(tmp_path, _load(tmp_path, spec))
    wf.dry_run = True
    assert e2e_tests.write(wf, Console()) == []
    assert not list(tmp_path.rglob("*.llm_api.yaml"))
    assert not list(tmp_path.rglob("e2e_cases.yaml"))
    compact_cases = {
        c["member"]: c for c in e2e_tests.cases(wf)["cases"] if c["feature"] == "compact"
    }
    assert compact_cases["tep4"]["llm"]["max_batch_size"] == 12
    assert compact_cases["dep4"]["llm"]["max_batch_size"] == 3
    assert compact_cases["dep4"]["llm"]["speculative_config"]["max_draft_len"] == 2


def test_build_case_forwards_model_name_to_external_reference_lookup_and_dataset_path(
    tmp_path: Path,
) -> None:
    external = tmp_path / "external_refs.yaml"
    external.write_text(
        yaml.safe_dump(
            {
                "org/override-model": [{"accuracy": 91.2, "num_samples": 100}],
            }
        ),
        encoding="utf-8",
    )
    spec = _spec(tmp_path, members=["tp1"])
    spec["accuracy"]["reference_yaml"] = str(external)
    spec["accuracy"]["dataset_path"] = f"{spec['environment']['env']['LLM_MODELS_ROOT']}/local/mmlu"
    spec["verification"] = {
        "core": {
            "e2e": {"datasets": ["mmlu"]},
            "explicit": {
                "purpose": "explicit evaluator_kwargs dataset_path overrides accuracy.dataset_path",
                "datasets": ["mmlu"],
                "evaluator_kwargs": {"dataset_path": "/custom/mmlu"},
            },
        }
    }
    data = _load(tmp_path, spec)
    case = e2e.build_case(
        _environment(),
        data,
        _test(data, "core", "e2e"),
        "tp1",
        [],
        model_name="org/override-model",
    )
    bench = case["datasets"][0]
    assert bench["reference_entry"] == {"accuracy": 91.2, "num_samples": 100}
    assert bench["evaluator_kwargs"]["dataset_path"] == "${LLM_MODELS_ROOT}/local/mmlu"

    explicit = e2e.build_case(
        _environment(),
        data,
        _test(data, "core", "explicit"),
        "tp1",
        [],
        model_name="org/override-model",
    )
    assert explicit["datasets"][0]["evaluator_kwargs"]["dataset_path"] == "/custom/mmlu"

    # A host-local `accuracy.dataset_path` outside `LLM_MODELS_ROOT` for a known benchmark
    # (`gsm8k`) is served through `staged_models_root_env` and omitted from `e2e_cases.yaml`.
    local_spec = _spec(tmp_path, members=["tp1"])
    local_spec["features"] = ["dflash"]
    local_spec["accuracy"]["dataset_path"] = "/scratch/user/run/datasets/gsm8k"
    local_data = _load(tmp_path, local_spec)
    dflash_case = e2e.build_case(
        _environment(),
        local_data,
        _test(local_data, "dflash", "e2e"),
        "tp1",
        ["dflash"],
    )
    by_name = {d["name"]: d for d in dflash_case["datasets"]}
    assert "dataset_path" not in by_name["gsm8k"]["evaluator_kwargs"]
    assert by_name["acceptance"]["workload"]["dataset"]["source"] == (
        "${LLM_MODELS_ROOT}/datasets/openai/gsm8k"
    )
    assert by_name["acceptance"]["workload"]["dataset"]["config"] == "main"

    # Even with no `LLM_MODELS_ROOT` declared in `environment.env`, known-benchmark
    # `accuracy.dataset_path` stays out of committed `e2e_cases.yaml` and mounts at runtime.
    from agent_flow.workflows.trtllm_modeling_v2.checks import gate_cli
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute.environment import RunEnvironment

    ds_dir = tmp_path / "offline-gsm8k"
    ds_dir.mkdir()
    (ds_dir / "main.parquet").write_text("ok", encoding="utf-8")
    rootless_spec = _spec(tmp_path, members=["tp1"])
    rootless_spec["environment"].pop("env", None)
    rootless_spec["accuracy"]["dataset_path"] = str(ds_dir)
    rootless_data = _load(tmp_path, rootless_spec)
    rootless_case = e2e.build_case(
        RunEnvironment(kind="local", python="/p", env={}),
        rootless_data,
        _test(rootless_data, "core", "e2e"),
        "tp1",
        [],
    )
    rootless_by_name = {d["name"]: d for d in rootless_case["datasets"]}
    assert "dataset_path" not in rootless_by_name["gsm8k"]["evaluator_kwargs"]
    mounted = gate_cli.staged_models_root_env(
        None, rootless_data, ["gsm8k"], overlay_dir=tmp_path / "ov"
    )
    assert (
        Path(mounted["LLM_MODELS_ROOT"]) / "datasets/openai/gsm8k"
    ).resolve() == ds_dir.resolve()
    rootless_data["accuracy"]["dataset_path"] = str(tmp_path / "missing-gsm8k")
    with pytest.raises(ValueError, match="accuracy.dataset_path does not exist"):
        gate_cli.staged_models_root_env(tmp_path / "ws", rootless_data, ["gsm8k"])


def test_named_serve_tests_use_unique_workdirs_and_apply_test_env(tmp_path: Path) -> None:
    from agent_flow.workflows.trtllm_modeling_v2.checks import gate_cli
    from agent_flow.workflows.trtllm_modeling_v2.checks.harness import serve_driver, workload_io
    from agent_flow.workflows.trtllm_modeling_v2.infra.compute.commands import CommandResult

    spec = _spec(tmp_path, members=["tp1"])
    spec["verification"] = {
        "core": {
            "serve_a": {
                "purpose": "first serve check",
                "datasets": ["generate"],
                "serve": True,
                "prompt": "Prompt A",
                "env": {"SERVE_TEST_VAR": "alpha"},
            },
            "serve_b": {
                "purpose": "second serve check",
                "datasets": ["generate"],
                "serve": True,
                "prompt": "Prompt B",
                "env": {"SERVE_TEST_VAR": "beta"},
            },
        }
    }
    data = _load(tmp_path, spec)
    answer = {"index": 0, "status": 200, "text": "ok"}
    stdout = (
        f"{workload_io.RECORD_MARKER} {json.dumps(answer)}\n"
        f"{serve_driver.SERVER_MARKER} {json.dumps({'healthy': True, 'boot_s': 1.0})}\n"
    )
    commands: list[str] = []

    def runner(command: str, _env, _timeout: int) -> CommandResult:
        commands.append(command)
        model_core_records(command, TARGET, 1)
        return CommandResult(returncode=0, stdout=stdout)

    workdir = tmp_path / "gates" / "core"
    for name in ("serve_a", "serve_b"):
        res = gate_cli.dispatch_test(
            _environment(1),
            test=_test(data, "core", name),
            spec=data,
            member="tp1",
            features=[],
            workdir=workdir,
            runner=runner,
            family=FAMILY,
            target_rel=TARGET,
        )
        assert res.passed, res.detail

    spec_paths = sorted(workdir.rglob("serve.core.tp1.json"))
    assert len(spec_paths) == 2
    assert spec_paths[0].parent != spec_paths[1].parent
    assert str(spec_paths[0]) in commands[0] or str(spec_paths[0]) in commands[1]
    assert str(spec_paths[1]) in commands[0] or str(spec_paths[1]) in commands[1]
    prompts = {
        json.loads(p.read_text(encoding="utf-8"))["requests"][0]["body"]["prompt"]
        for p in spec_paths
    }
    assert prompts == {"Prompt A", "Prompt B"}
    assert "SERVE_TEST_VAR=alpha" in commands[0]
    assert "SERVE_TEST_VAR=beta" in commands[1]


@pytest.mark.parametrize("dataset", ["passkey_retrieval_64k", "passkey_retrieval_128k"])
def test_unimplemented_passkey_datasets_are_rejected_in_validation(
    tmp_path: Path, dataset: str
) -> None:
    spec = _spec(tmp_path, members=["tp1"])
    spec["verification"] = {
        "core": {
            "long_ctx": {
                "purpose": "attempt passkey dataset",
                "datasets": [dataset],
            }
        }
    }
    with pytest.raises(task_schema.TaskSchemaError, match="not in the catalog"):
        _load(tmp_path, spec)
