# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Single-node coverage narrowing, including multi-GPU stage families."""

import difflib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts import blocks as block_utils
from cbts.command import main as main_module
from cbts.coverage import tier
from cbts.coverage.selection import selector
from cbts.rules.base import PRInputs, RuleResult

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("bound", ["file", "consumer", "consumer_only"])
def test_projection_distinguishes_file_bounds_from_runtime_consumers(
    tmp_path: Path, bound: str
) -> None:
    stage, family = "H100-PyTorch-1", "H100-PyTorch"
    a, b, overlap, fallback = [f"test_x.py::test_{s}" for s in ["a", "b", "overlap", "fallback"]]
    direct_tests = {f"{stage}/{entry}" for entry in [a, b, overlap]}
    twin = "test_x.py::test_twin"
    fallback_tests = {f"{stage}/{entry}" for entry in [fallback, twin, overlap]}
    path = "tensorrt_llm/direct.py"
    dependency = "tensorrt_llm/dependency.py"
    old = {path: "def load():\n    return 1\n", dependency: "def helper():\n    return 1\n"}
    new = {path: "def load():\n    return 2\n", dependency: "def helper():\n    return 2\n"}
    if bound == "consumer_only":
        del old[path], new[path]
    if bound != "file":
        old[dependency] = "VALUE = 1\ndef consume():\n    return VALUE\n"
        new[dependency] = "VALUE = 2\ndef consume():\n    return VALUE\n"
    for file, source in new.items():
        target = tmp_path / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source)
    diffs = {
        file: "".join(difflib.unified_diff(old[file].splitlines(True), source.splitlines(True)))
        for file, source in new.items()
    }

    class MixedDB:
        def file_has_touch_rows(self, file: str) -> bool:
            return file in new

        def tests_touching_func(self, file: str, qualname: str) -> set[str]:
            if (file, qualname) == (path, "load"):
                return direct_tests.copy()
            if (file, qualname) == (dependency, "consume"):
                return fallback_tests.copy()
            return set()

        def tests_touching_file(self, file: str) -> set[str]:
            return direct_tests.copy() if file == path else fallback_tests.copy()

        def known_by_family(self) -> dict[str, set[str]]:
            return {family: {a, b, overlap, fallback, twin}}

        def untrusted_tests(self, *_args) -> set[str]:
            return set()

        def model_classes_by_family(
            self, *_args
        ) -> dict[tuple[str, str], frozenset[tuple[str, str]]]:
            return {
                (family, entry): frozenset({("modeling_x.py", "Model")})
                for entry in [a, b, overlap, fallback, twin]
            }

    db = MixedDB()
    cov = selector.CoverageSelector(db, tmp_path).decide(list(new), diffs)
    assert cov.ok, cov.reason
    expected_direct = {} if bound == "consumer_only" else {(path, "load"): direct_tests}
    assert cov.changed_function_tests == expected_direct
    if bound != "file":
        assert cov.consumer_function_tests == {(dependency, "consume"): fallback_tests}
        assert not cov.dependency_impacted
    else:
        assert not cov.consumer_function_tests
        assert cov.dependency_impacted == {family: {overlap, fallback, twin}}
    result, _ = tier.apply_coverage_tier(
        PRInputs(list(new), diffs),
        [],
        set(),
        {stage: block_utils.Stage(stage, "gpu", "x86", 1, 1)},
        SimpleNamespace(blocks=[block_utils.Block("gpu", 0, {}, [a, b, overlap, fallback, twin])]),
        tmp_path,
        db,
    )
    assert result is not None
    if bound == "consumer_only":
        assert result.coverage_dedup["groups"][0]["group_size"] == 3
        assert result.coverage_dedup["groups"][0]["representatives"] == [fallback, overlap]
        assert result.removed == {("gpu", 0): {a, b, twin}}
        return
    # The overlap has its own two-function signature, or is pinned by the file bound.
    if bound == "consumer":
        assert result.removed == {("gpu", 0): {b, twin}}
        assert result.detail["dependency_protected_tests"] == 0
        assert result.detail["consumer_functions"] == 1
    else:
        assert result.removed == {("gpu", 0): {b}}
        assert result.must_run_reasons["dependency_bound"] == 3
        assert result.detail["dependency_protected_tests"] == 3
    assert result.coverage_dedup["groups"][0]["group_size"] == 2


def test_dependency_overlap_in_later_shared_family_is_not_a_direct_only_hit() -> None:
    entry = "test_x.py::test_overlap"
    cov = selector.CoverageResult(
        ok=True,
        reason="",
        impacted={"A100": {entry}, "H100": {entry}},
        dependency_impacted={"H100": {entry}},
    )
    assert (
        tier._entry_reason(
            entry,
            ["A100", "H100"],
            set(),
            cov,
            {"A100": {entry}, "H100": {entry}},
            set(),
        )
        == "dependency_bound"
    )


@pytest.mark.parametrize("tier1_mode", ["filtered", "whole_stage", "unmatched_filter"])
def test_dedup_only_removes_tier2_only_hits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tier1_mode: str
) -> None:
    name = "H100-PyTorch-1"
    family = "H100-PyTorch"
    tier1, a, b = [f"test_x.py::test_{suffix}" for suffix in ["0_tier1", "a", "b"]]
    entries = {tier1, a, b}
    cov = selector.CoverageResult(
        ok=True,
        reason="",
        impacted={family: entries},
        skippable={family: set()},
        changed_function_tests={
            ("tensorrt_llm/example.py", "load"): {f"{name}/{entry}" for entry in entries}
        },
    )
    monkeypatch.setattr(
        tier,
        "CoverageSelector",
        lambda *args, **kwargs: SimpleNamespace(
            decide=lambda *args, **kwargs: cov,
            untrusted_families=lambda: set(),
        ),
    )
    rule = RuleResult(
        handled_files={"tests/unittest/test_x.py"},
        affected_stages={name},
        scope="testsonly",
        reason="explicit Tier-1 selection",
        block_filters={("gpu", 0): {tier1: {tier1}}} if tier1_mode == "filtered" else {},
    )
    if tier1_mode == "unmatched_filter":
        rule.block_filters[("gpu", 0)] = {"missing": {"missing"}}
    result, _ = tier.apply_coverage_tier(
        PRInputs(["tensorrt_llm/example.py", "tests/unittest/test_x.py"], {}),
        [(None, rule)],
        rule.handled_files,
        {name: block_utils.Stage(name, "gpu", "x86", 1, 1)},
        SimpleNamespace(blocks=[block_utils.Block("gpu", 0, {}, [tier1, b, a])]),
        tmp_path,
        SimpleNamespace(
            file_has_touch_rows=lambda _: True,
            known_by_family=lambda: {family: entries},
            model_classes_by_family=lambda *_args: {
                (family, entry): frozenset({("tensorrt_llm/_torch/models/modeling_x.py", "Model")})
                for entry in entries
            },
        ),
    )
    assert result is not None
    assert result.removed == ({("gpu", 0): {b}} if tier1_mode == "filtered" else {})
    assert result.detail["dedup"]["removed_cases"] == (1 if tier1_mode == "filtered" else 0)
    if tier1_mode == "filtered":
        (group,) = result.coverage_dedup["groups"]
        assert group["group_size"] == 2
        assert group["representatives"] == [a]
        assert group["removed"] == [b]
    else:
        assert not result.coverage_dedup["groups"]


def test_single_node_multi_gpu_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    safe, impacted, untrusted, missing = [
        f"test_x.py::test_{s}" for s in ("safe", "impacted", "untrusted", "missing")
    ]
    names = [
        "H100-PyTorch-1",
        "H100-4_GPUs-PyTorch-1",
        "H100-4_GPUs-PyTorch-2",
        "H100-8_GPUs-PyTorch-1",
        "H100-4_GPUs-PyTorch-Post-Merge-1",
        "GB200-8_GPUs-2_Nodes-PyTorch-1",
        "A10-PyTorch-1",  # No instrumented family at all.
    ]
    stages = {name: block_utils.Stage(name, str(i), "x86", 1, 4) for i, name in enumerate(names)}
    blocks = [block_utils.Block(s.yaml_stem, 0, {}, [safe]) for s in stages.values()]
    blocks[1].tests = blocks[2].tests = [safe, impacted, untrusted, missing]
    index = SimpleNamespace(blocks=blocks)
    family = "H100-4_GPUs-PyTorch"
    known = {name.rsplit("-", 1)[0]: {safe} for name in names[:-1]}
    known[family] = {safe, impacted, untrusted}
    cov = selector.CoverageResult(
        ok=True, reason="", impacted={family: {impacted}}, skippable=known
    )
    monkeypatch.setattr(
        tier,
        "CoverageSelector",
        lambda *a, **kw: SimpleNamespace(
            decide=lambda *a, **kw: cov,
            untrusted_families=lambda: {f"{family}/{untrusted}"},
        ),
    )
    db = SimpleNamespace(known_by_family=lambda: known, file_has_touch_rows=lambda _: True)
    result, _ = tier.apply_coverage_tier(
        PRInputs(["tensorrt_llm/example.py"], {}),
        [],
        set(),
        stages,
        index,
        tmp_path,
        db,
    )
    assert result is not None
    assert result.dropped == {names[0], names[3], names[4]}
    assert result.affected_stages == {names[1], names[2], names[5], names[6]}
    assert ("5", 0) not in result.removed  # Multi-node stays at baseline.
    assert ("6", 0) not in result.removed  # Missing family stays at baseline.
    assert result.removed[("1", 0)] == result.removed[("2", 0)] == {safe}
    assert result.must_run_reasons == {"impacted": 2, "untrusted": 2, "no_data": 2}

    counts, splits = tier.compute_coverage_stage_counts(
        result.affected_stages,
        stages,
        index,
        result.removed,
        {},
    )
    assert counts[names[1]] == counts[names[2]] == 3
    assert splits[names[1]] == splits[names[2]] == 1
    assert names[5] not in counts
    _, splits_with_qa = tier.compute_coverage_stage_counts(
        result.affected_stages,
        stages,
        index,
        result.removed,
        {impacted: 1000.0, "qa/stress.py::test_long": 28800.0},
    )
    assert splits_with_qa[names[1]] == splits_with_qa[names[2]] == 1
    src = tmp_path / "src"
    src.mkdir()
    (src / "1.yml").write_text(yaml.safe_dump({"1": [{"tests": blocks[1].tests}]}))
    tier.write_coverage_test_db(src, tmp_path / "out", result.removed)
    assert yaml.safe_load((tmp_path / "out/1.yml").read_text())["1"][0]["tests"] == [
        impacted,
        untrusted,
        missing,
    ]


@pytest.mark.parametrize("other", ["GB200-8_GPUs-2_Nodes-PyTorch-1", "A10-PyTorch-1"])
def test_shared_block_requires_all_served_stages_supported(other: str) -> None:
    single = "H100-4_GPUs-PyTorch-1"
    stages = {n: block_utils.Stage(n, "shared", "x86", 1, 1) for n in (single, other)}
    known = {single.rsplit("-", 1)[0]: {"test_x.py::test_safe"}}
    if "_Nodes" in other:
        known[other.rsplit("-", 1)[0]] = {"test_x.py::test_safe"}
    cov = selector.CoverageResult(ok=True, reason="", skippable=known)
    index = SimpleNamespace(blocks=[block_utils.Block("shared", 0, {}, ["test_x.py::test_safe"])])
    removed, candidates, _ = tier._build_narrowing(cov, stages, index, [], known, set())
    assert removed == {}
    assert not candidates
    assert not tier._empty_stages(stages, index, removed)


def test_main_does_not_force_dropped_multi_gpu_back_to_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    single, multi = "H100-PyTorch-1", "H100-4_GPUs-PyTorch-1"
    stages = {n: block_utils.Stage(n, "sample", "x86", 1, 1) for n in (single, multi)}
    test_db = tmp_path / "test-db"
    test_db.mkdir()
    (test_db / "sample.yml").write_text("sample: []\n")
    stage_config = tmp_path / "stage_configs.json"
    stage_config.touch()
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps({"changed_files": ["tensorrt_llm/example.py"]}))
    meta = tmp_path / "meta.json"
    meta.write_text('{"drift": 0}')
    monkeypatch.setattr(main_module, "parse_stages", lambda *a, **kw: stages)
    monkeypatch.setattr(main_module, "build_rules", lambda *a: [])
    monkeypatch.setattr(main_module, "open_db", lambda *a: None)
    monkeypatch.setattr(
        main_module,
        "apply_coverage_tier",
        lambda *a, **kw: (tier.CoverageTierResult(affected_stages={single}, dropped={multi}), ""),
    )
    assert (
        main_module._run(
            main_module._Args(
                input_json=str(input_path),
                repo_root=str(tmp_path),
                test_db=str(test_db),
                stage_config_file=str(stage_config),
                coverage_db="unused.sqlite",
                coverage_db_meta=str(meta),
                list_needed_diffs=False,
                no_data_policy="file",
            )
        )
        == 0
    )
    decision = json.loads(capfd.readouterr().out)
    assert decision["scope"] == "coverage"
    assert decision["affected_stages"] == [single]
    assert decision["coverage_dropped_stages"] == [multi]
    assert decision["enable_multi_gpu"] is False


def test_main_deduplicates_by_default_and_preserves_declaration_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    stage = "H100-1"
    entries = ["x.py::test_a", "x.py::test_b", "x.py::test_c", "x.py::test_d"]
    a, b, c, d = entries
    test_db = tmp_path / "test-db"
    test_db.mkdir()
    (test_db / "l0_gpu.yml").write_text(yaml.safe_dump({"l0_gpu": [{"tests": entries}]}))
    stage_config = tmp_path / "test_stage_configs.json"
    stage_config.write_text("{}")
    config, helper = "tensorrt_llm/config.py", "tensorrt_llm/helper.py"
    inputs = tmp_path / "input.json"
    inputs.write_text(json.dumps({"changed_files": [config, helper]}))
    cov = selector.CoverageResult(
        ok=True,
        reason="",
        impacted={"H100": set(entries)},
        skippable={"H100": set()},
        changed_function_tests={(helper, "f"): {f"{stage}/{e}" for e in entries}},
        declaration_function_tests={(config, "Config"): {f"{stage}/{a}", f"{stage}/{b}"}},
    )
    monkeypatch.setattr(
        tier,
        "CoverageSelector",
        lambda *a, **kw: SimpleNamespace(
            decide=lambda *a, **kw: cov, untrusted_families=lambda: set()
        ),
    )
    monkeypatch.setattr(
        main_module,
        "parse_stages",
        lambda *args, **kw: {stage: block_utils.Stage(stage, "l0_gpu", "x86", 1, 1)},
    )
    monkeypatch.setattr(main_module, "build_rules", lambda *a: [])
    monkeypatch.setattr(
        main_module,
        "open_db",
        lambda *args: SimpleNamespace(
            file_has_touch_rows=lambda _: True,
            known_by_family=lambda: {"H100": set(entries)},
            model_classes_by_family=lambda *args: {
                ("H100", e): frozenset({("model.py", "Model")}) for e in entries
            },
        ),
    )
    args = [
        str(inputs),
        "--repo-root",
        str(tmp_path),
        "--test-db",
        str(test_db),
        "--stage-config-file",
        str(stage_config),
        "--coverage-db",
        "test.sqlite",
    ]
    output = CliRunner().invoke(main_module.main, args)
    assert output.exit_code == 0, output.output
    decision = json.loads(output.stdout)
    assert decision["scope"] == "coverage"
    record = decision["coverage_dedup"]
    summary = decision["reasons"][-1]["dedup"]
    assert "coverage_dedup" in output.stderr
    assert all(not isinstance(v, (list, dict)) for v in summary.values())
    assert record["applied"] is True
    assert summary["removed_cases"] == record["removed_cases"] == 2
    groups = {tuple(group["functions"]): group for group in record["groups"]}
    mixed = groups[(f"{config}::Config", f"{helper}::f")]
    direct = groups[(f"{helper}::f",)]
    for group, kept, removed in [(mixed, a, b), (direct, c, d)]:
        assert group["group_size"] == 2
        assert group["representatives"] == [kept]
        assert group["removed"] == [removed]
    rendered = yaml.safe_load((tmp_path / "cbts_test_db/l0_gpu.yml").read_text())
    assert rendered["l0_gpu"][0]["tests"] == [a, c]

    # Changes to the runner's skip list must not change the Tier-2 selection.
    waives = tmp_path / "tests/integration/test_lists/waives.txt"
    waives.parent.mkdir(parents=True)
    waives.write_text(f"full:H100/{a} SKIP (bug)\n{d} SKIP (bug)\n")
    retry = CliRunner().invoke(main_module.main, args)
    assert retry.exit_code == 0, retry.output
    assert json.loads(retry.stdout)["coverage_dedup"] == record
    assert yaml.safe_load((tmp_path / "cbts_test_db/l0_gpu.yml").read_text()) == rendered
