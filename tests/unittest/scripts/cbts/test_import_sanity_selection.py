# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Import sanity composes with the existing runtime coverage policy."""

import difflib
import json
from pathlib import Path

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage, YAMLIndex, parse_stages_from_groovy
from cbts.command.main import Selector, _Args, _run
from cbts.coverage.selection.python_change_analysis import (
    analyze_execution_phases,
    analyze_python_changes,
    import_executed_qualnames,
    qualnames_for_lines,
)
from cbts.coverage.selection.selector import CoverageSelector
from cbts.coverage.tier import apply_coverage_tier
from cbts.rules.base import PRInputs
from cbts.rules.import_sanity import ImportSanityRule
from cbts.rules.test_list import TestListRule as _TestListRule

pytestmark = pytest.mark.cpu_only

Case = tuple[str, Path, YAMLIndex, dict[str, Stage]]


def _diff(before: str, after: str) -> str:
    return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True)))


@pytest.mark.parametrize(
    ("before", "after", "imports", "runtime"),
    [
        ("VALUE = 1\n", "VALUE = 2\n", {"<module>"}, set()),
        ("import old\n", "import new\n", {"<module>"}, set()),
        ("VALUE = 1\nOTHER = 2\n", "OTHER = 2\n", {"<module>"}, set()),
        ("class C:\n    value = 1\n", "class C:\n    value = 2\n", {"C"}, set()),
        ("def f(x=1): return x\n", "def f(x=2): return x\n", {"<module>"}, {"f"}),
        ("def f(x=1, /): return x\n", "def f(x, /): return x\n", {"<module>"}, {"f"}),
        ("def f(*, x): return x\n", "def f(*, x=None): return x\n", {"<module>"}, {"f"}),
        ("def f(x=1): return x\n", "def f(y=0, x=1): return x\n", {"<module>"}, set()),
        ("def f():\n    return 1\n", "def f():\n    return 2\n", set(), {"f"}),
        ("def f(): return 1\n", "def f(): return 2\n", set(), {"f"}),
        ("def f(): return 1\n", "async def f(): return 1\n", {"<module>"}, set()),
        ("", "def f(): return 1\n", {"<module>"}, {"f"}),
        ("def f(): return 1\n", "", {"<module>"}, {"f"}),
        (
            "VALUE = 1\ndef f():\n    return 1\n",
            "VALUE = 2\ndef f():\n    return 2\n",
            {"<module>"},
            {"f"},
        ),
        ("# before\ndef f(): return 1\n", "# after\ndef f(): return 1\n", set(), set()),
        (
            "@first\ndef f(): return 1\n",
            "@second\ndef f(): return 1\n",
            {"<module>"},
            set(),
        ),
    ],
)
def test_execution_phase_attribution(
    before: str, after: str, imports: set[str], runtime: set[str]
) -> None:
    result = analyze_execution_phases(after, before)
    assert not result.limitation
    assert result.import_qualnames == imports
    assert result.runtime_qualnames == runtime


class _DB:
    def __init__(self, *, function_rows: bool = True, file_rows: bool = True) -> None:
        self.function_rows = function_rows
        self.file_rows = file_rows

    def file_has_touch_rows(self, _path: str) -> bool:
        return self.file_rows

    def tests_touching_func(self, _path: str, name: str) -> set[str]:
        return (
            {"A10-PyTorch-1/test_x.py::test_caller"}
            if name == "caller" and self.function_rows
            else set()
        )

    def tests_touching_file(self, _path: str) -> set[str]:
        return {f"A10-PyTorch-1/{name}" for name in self.known_by_family()["A10-PyTorch"]}

    def known_by_family(self) -> dict[str, set[str]]:
        return {"A10-PyTorch": {"test_x.py::test_caller", "test_x.py::test_unrelated"}}

    def untrusted_tests(self, *_args: object) -> set[str]:
        return set()


@pytest.fixture
def setup_case(tmp_path: Path) -> Case:
    path = "examples/helper.py"
    source = tmp_path / path
    source.parent.mkdir()
    index = YAMLIndex()
    index.blocks = [
        Block("l0_sanity_check", 0, {}, ["llmapi/test_llm_examples.py::test_llmapi_quickstart"]),
        Block("l0_a10", 0, {}, ["test_x.py::test_caller", "test_x.py::test_unrelated"]),
    ]
    stages = {
        "A10-PyTorch-1": Stage("A10-PyTorch-1", "l0_a10", "x86", 1, 1),
    }
    return path, source, index, stages


def test_import_only_is_handled_without_coverage(setup_case: Case, tmp_path: Path) -> None:
    path, source, index, stages = setup_case
    source.write_text("VALUE = opaque_registration()\n")
    pr = PRInputs([path], {path: _diff("VALUE = 1\n", source.read_text())})
    selector = Selector(stages)
    result = selector.run(pr, [ImportSanityRule(tmp_path)])
    assert result.scope == "importsanityonly"
    assert selector.handled == {path}
    assert not result.affected_stages
    assert not result.block_filters
    assert result.sanity_required
    assert not result.perfsanity_required


@pytest.mark.parametrize(
    ("before", "qualname"),
    [
        (
            "class Attention:\n    def __init__(self, *, flag=False):\n        pass\n",
            "Attention.__init__",
        ),
        ("def caller(flag=False): return flag\n", "caller"),
    ],
)
def test_changed_default_keeps_sanity_and_runtime_hits(
    setup_case: Case, tmp_path: Path, before: str, qualname: str
) -> None:
    path, source, index, stages = setup_case
    source.write_text(before.replace("False", "True"))
    pr = PRInputs([path], {path: _diff(before, source.read_text())})
    selector = Selector(stages)
    assert selector.run(pr, [ImportSanityRule(tmp_path)]).scope is None

    class DefaultDB(_DB):
        def tests_touching_func(self, _path: str, name: str) -> set[str]:
            return {"A10-PyTorch-1/test_x.py::test_caller"} if name == qualname else set()

    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, DefaultDB()
    )
    assert tier is not None, note
    assert tier.sanity_required
    assert tier.removed == {("l0_a10", 0): {"test_x.py::test_unrelated"}}


@pytest.mark.parametrize("function_rows", [False, True])
def test_mixed_edit_keeps_runtime_function_or_file_coverage(
    setup_case: Case, tmp_path: Path, function_rows: bool
) -> None:
    path, source, index, stages = setup_case
    before = "VALUE = 1\ndef caller():\n    return 1\n"
    source.write_text("VALUE = external_factory()\ndef caller():\n    return 2\n")
    pr = PRInputs([path], {path: _diff(before, source.read_text())})
    selector = Selector(stages)
    assert selector.run(pr, [ImportSanityRule(tmp_path)]).scope is None
    assert not selector.handled
    tier, note = apply_coverage_tier(
        pr,
        selector.pairs,
        selector.handled,
        stages,
        index,
        tmp_path,
        _DB(function_rows=function_rows),
    )
    assert tier is not None, note
    assert ("l0_sanity_check", 0) not in tier.removed
    if function_rows:
        assert tier.removed[("l0_a10", 0)] == {"test_x.py::test_unrelated"}
    else:
        assert not tier.removed  # Default no-data policy remains whole-file.


@pytest.mark.parametrize("value", ["2", "external_factory()"])
def test_mixed_edit_without_file_coverage_keeps_sanity_only(
    setup_case: Case, tmp_path: Path, value: str
) -> None:
    path, source, index, stages = setup_case
    before = "VALUE = 1\ndef caller(): return 1\n"
    source.write_text(f"VALUE = {value}\ndef caller(): return 2\n")
    pr = PRInputs([path], {path: _diff(before, source.read_text())})
    selector = Selector(stages)
    selector.run(pr, [ImportSanityRule(tmp_path)])
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, _DB(file_rows=False)
    )
    assert tier is not None, note
    assert tier.sanity_required
    assert tier.detail["import_sanity_files"] == [path]
    assert tier.detail["zero_touch_files"] == [path]
    assert tier.detail["impacted"] == 0
    assert ("l0_sanity_check", 0) not in tier.removed
    assert tier.removed[("l0_a10", 0)] == {"test_x.py::test_caller", "test_x.py::test_unrelated"}


@pytest.mark.parametrize("file_rows", [False, True])
def test_mixed_runtime_shared_fixture_requires_sanity(tmp_path: Path, file_rows: bool) -> None:
    path = "examples/helper.py"
    before = (
        "import pytest\nVALUE = 1\ndef caller():\n    return 1\n"
        "@pytest.fixture(scope='session')\ndef shared():\n    return caller()\n"
    )
    after = before.replace("VALUE = 1", "VALUE = 2").replace("return 1", "return 2")
    result = CoverageSelector(
        _DB(file_rows=file_rows), tmp_path, read_source=lambda _: after, import_sanity_files={path}
    ).decide([path], {path: _diff(before, after)})
    assert not result.ok
    assert "shared" in result.reason
    with_sanity = CoverageSelector(
        _DB(file_rows=file_rows),
        tmp_path,
        read_source=lambda _: after,
        import_sanity_files={path},
        allow_shared_state_sanity=True,
    ).decide([path], {path: _diff(before, after)})
    assert with_sanity.ok, with_sanity.reason
    assert with_sanity.shared_state_sanity == {path: f"{path}::shared (shared fixture)"}
    assert bool(with_sanity.impacted) == file_rows


@pytest.mark.parametrize("mutation", ["self.value = 2", "os.environ['KEY'] = '2'"])
def test_shared_state_keeps_full_sanity_and_direct_hits_without_import_rule(
    setup_case: Case, tmp_path: Path, mutation: str
) -> None:
    path, source, index, stages = setup_case
    after = f"def caller(self):\n    {mutation}\n"
    source.write_text(after)
    pr = PRInputs([path], {path: _diff(after.replace("2", "1"), after)})
    assert ImportSanityRule(tmp_path).apply(pr) is None
    stages["Sanity-1"] = Stage("Sanity-1", "l0_sanity_check", "x86", 1, 1)

    class SanityDB(_DB):
        def known_by_family(self) -> dict[str, set[str]]:
            return {**super().known_by_family(), "Sanity": set(index.blocks[0].tests)}

    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, SanityDB())
    assert tier is not None, note
    assert tier.sanity_required
    assert tier.detail["shared_state_sanity"] == {path: f"{path}::caller (stateful helper)"}
    assert "import_sanity_files" not in tier.detail
    assert "Sanity-1" in tier.affected_stages
    assert tier.removed == {("l0_a10", 0): {"test_x.py::test_unrelated"}}


def test_body_only_does_not_request_package_sanity(setup_case: Case, tmp_path: Path) -> None:
    path, source, index, stages = setup_case
    source.write_text("def caller(): return 2\n")
    pr = PRInputs([path], {path: _diff("def caller(): return 1\n", source.read_text())})
    assert ImportSanityRule(tmp_path).apply(pr) is None


def test_local_class_body_keeps_factory_hits(setup_case: Case, tmp_path: Path) -> None:
    path, source, index, stages = setup_case
    before = (
        "class Outer:\n    class Inner: pass\n"
        "def caller():\n    class Local:\n        value = 1\n"
        "        def method(self): return self.value\n    return Local\n"
    )
    after = before.replace("value = 1", "value = opaque_registration()")
    source.write_text(after)
    pr = PRInputs([path], {path: _diff(before, after)})
    assert import_executed_qualnames(after) == {"<module>", "Outer", "Outer.Inner"}
    assert qualnames_for_lines(after, {5}) == ({"caller"}, True)
    assert qualnames_for_lines(after, {6}) == ({"caller.<locals>.Local.method"}, True)
    assert not analyze_python_changes(after, {5}, {}, pre_source=before).limitation
    assert ImportSanityRule(tmp_path).apply(pr) is None
    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, _DB())
    assert tier is not None, note
    assert tier.removed == {("l0_a10", 0): {"test_x.py::test_unrelated"}}


@pytest.mark.parametrize("reason", ["impacted", "untrusted", "unaffected"])
def test_bounded_import_preserves_dynamic_package_sanity(
    setup_case: Case, tmp_path: Path, reason: str
) -> None:
    path, source, index, stages = setup_case
    before = "VALUE = 1\ndef caller():\n    return VALUE\n"
    source.write_text(before.replace("VALUE = 1", "VALUE = 2"))
    pr = PRInputs([path], {path: _diff(before, source.read_text())})
    # Jenkins generates this stage dynamically, outside the parsed stage map.
    family = "A100X-PackageSanityCheck-PY312-UB2404"
    entry = index.blocks[0].tests[0]
    test = f"{family}/{entry}"

    class SanityDB(_DB):
        def known_by_family(self) -> dict[str, set[str]]:
            return {**super().known_by_family(), family: {entry}}

        def tests_touching_func(self, path: str, name: str) -> set[str]:
            return {test} if name == "caller" and reason == "impacted" else set()

        def untrusted_tests(self, *_args: object) -> set[str]:
            return {test} if reason == "untrusted" else set()

    selector = Selector(stages)
    selector.run(pr, [ImportSanityRule(tmp_path)])
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, SanityDB()
    )
    assert tier is not None, note
    assert tier.sanity_required == (reason != "unaffected")
    assert ("l0_sanity_check", 0) not in tier.removed


def test_removed_definition_retains_old_runtime_rows(setup_case: Case, tmp_path: Path) -> None:
    path, source, index, stages = setup_case
    before = "def caller(): return 1\ndef other(): return 2\n"
    source.write_text("def other(): return 2\n")
    pr = PRInputs([path], {path: _diff(before, source.read_text())})
    selector = Selector(stages)
    selector.run(pr, [ImportSanityRule(tmp_path)])
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, _DB()
    )
    assert tier is not None, note
    assert tier.removed[("l0_a10", 0)] == {"test_x.py::test_unrelated"}


def test_import_only_needs_no_named_stages(setup_case: Case, tmp_path: Path) -> None:
    path, source, _, _ = setup_case
    source.write_text("VALUE = external_factory()\n")
    pr = PRInputs([path], {path: _diff("VALUE = 1\n", source.read_text())})
    result = Selector({}).run(pr, [ImportSanityRule(tmp_path)])
    assert result.scope == "importsanityonly"
    assert result.sanity_required
    assert not result.perfsanity_required
    assert not result.affected_stages


def test_repository_import_edit_uses_existing_package_sanity(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    root = Path(__file__).resolve().parents[4]
    path = "tensorrt_llm/__init__.py"
    source = (root / path).read_text()
    before = source + "\nCBTS_REMOVED_IMPORT_SENTINEL = opaque_registration()\n"
    result = ImportSanityRule(root).apply(PRInputs([path], {path: _diff(before, source)}))
    assert result is not None
    assert result.scope == "importsanityonly", result.reason
    assert result.handled_files == {path}
    assert not result.affected_stages
    assert not result.block_filters
    assert result.sanity_relevant
    # Execute the command boundary: an import-only edit needs neither coverage
    # nor an independent sanity inventory to produce an actionable decision.
    payload = tmp_path / "input.json"
    payload.write_text(
        json.dumps({"changed_files": [path], "diffs": {path: _diff(before, source)}})
    )
    assert _run(_Args(str(payload), False, str(root), None, None, None, None, "file")) == 0
    decision = json.loads(capfd.readouterr().out)
    assert decision["scope"] == "importsanityonly"
    assert decision["sanity_required"]
    assert not decision["perfsanity_required"]
    assert not decision["test_db_dir_override"]
    stages = parse_stages_from_groovy(root / "jenkins/L0_Test.groovy", include_post_merge=True)
    cpu = {name for name, stage in stages.items() if stage.yaml_stem == "l0_cpu"}
    assert {stages[name].cpu_arch for name in cpu} == {"x86", "sbsa"}
    assert set(decision["affected_stages"]) == cpu


@pytest.mark.parametrize("with_import", [False, True])
def test_cpu_and_gpu_list_edits_keep_full_cpu_only_for_import_sanity(
    setup_case: Case, tmp_path: Path, capfd: pytest.CaptureFixture[str], with_import: bool
) -> None:
    path, source, _, _ = setup_case
    diffs = {}
    if with_import:
        source.write_text("VALUE = opaque_registration()\n")
        diffs[path] = _diff("VALUE = 1\n", source.read_text())
    test_db = tmp_path / "tests/integration/test_lists/test-db"
    test_db.mkdir(parents=True)
    for stem in ("l0_cpu", "l0_a10"):
        suite = test_db / f"{stem}.yml"
        before = f"{stem}:\n- tests:\n  - test_x.py::test_original\n"
        after = before + "  - test_x.py::test_added\n"
        suite.write_text(after)
        diffs[str(suite.relative_to(tmp_path))] = _diff(before, after)
    (tmp_path / "jenkins").mkdir()
    (tmp_path / "jenkins/L0_Test.groovy").write_text(
        '"CPU-Generic-x86-1": ["cpu", "l0_cpu", 1, 2],\n'
        '"CPU-Generic-x86-2": ["cpu", "l0_cpu", 2, 2],\n'
        '"A10-PyTorch-1": ["a10", "l0_a10", 1, 1],\n'
    )
    payload = tmp_path / "input.json"
    payload.write_text(json.dumps({"changed_files": list(diffs), "diffs": diffs}))
    assert _run(_Args(str(payload), False, str(tmp_path), None, None, None, None, "file")) == 0
    decision = json.loads(capfd.readouterr().out)
    cpu = {"CPU-Generic-x86-1", "CPU-Generic-x86-2"}
    assert set(decision["affected_stages"]) == cpu | {"A10-PyTorch-1"}
    filtered = {"A10-PyTorch-1"} if with_import else set(decision["affected_stages"])
    assert decision["affected_stage_test_counts"] == dict.fromkeys(filtered, 1)
    assert decision["affected_stage_split_counts"] == dict.fromkeys(filtered, 1)
    override = tmp_path / decision["test_db_dir_override"]
    assert (override / "l0_cpu.yml").exists() == (not with_import)
    assert "test_original" not in (override / "l0_a10.yml").read_text()


def test_import_and_sanity_list_edit_keep_full_shared_suite(
    setup_case: Case, tmp_path: Path
) -> None:
    path, source, index, stages = setup_case
    source.write_text("VALUE = external_factory()\n")
    list_path = "tests/integration/test_lists/test-db/l0_sanity_check.yml"
    suite = tmp_path / list_path
    suite.parent.mkdir(parents=True)
    entry = index.blocks[0].tests[0]
    before = "l0_sanity_check:\n- tests:\n  - unittest/others/test_import_gpu_free.py\n"
    after = before + f"  - {entry}\n"
    suite.write_text(after)
    index = YAMLIndex.load(suite.parent)
    pr = PRInputs(
        [path, list_path],
        {path: _diff("VALUE = 1\n", source.read_text()), list_path: _diff(before, after)},
    )
    result = Selector(stages).run(
        pr, [ImportSanityRule(tmp_path), _TestListRule(index, stages, repo_root=tmp_path)]
    )
    assert result.scope == "testsonly"
    assert result.sanity_required
    assert not result.block_filters


@pytest.mark.parametrize("mixed", [False, True])
def test_bounded_import_keeps_consumers_and_runtime(
    setup_case: Case, tmp_path: Path, mixed: bool
) -> None:
    """A literal edit must retain its consumer even if that body did not change."""
    path, source, index, stages = setup_case
    before = "VALUE = 1\ndef caller():\n    return VALUE\ndef other():\n    return 1\n"
    after = before.replace("VALUE = 1", "VALUE = 2")
    if mixed:
        after = after.replace("return 1", "return 2")
    source.write_text(after)

    class ConsumerDB(_DB):
        def tests_touching_func(self, _path: str, name: str) -> set[str]:
            if name == "other":
                return {"A10-PyTorch-1/test_x.py::test_unrelated"}
            return super().tests_touching_func(_path, name)

    pr = PRInputs([path], {path: _diff(before, after)})
    selector = Selector(stages)
    result = selector.run(pr, [ImportSanityRule(tmp_path)])
    assert result.scope is None  # The rule cannot replace a reliable bound with sanity.
    assert not selector.handled
    rule = selector.pairs[0][1]
    assert rule.import_coverage_files == {path}
    assert not rule.import_sanity_files
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, ConsumerDB()
    )
    assert tier is not None, note
    assert tier.sanity_required == mixed  # Runtime keeps its existing sanity gate.
    assert tier.detail["import_sanity_files"] == []
    removed = tier.removed.get(("l0_a10", 0), set())
    assert "test_x.py::test_caller" not in removed
    assert ("test_x.py::test_unrelated" not in removed) == mixed


@pytest.mark.parametrize("external", [False, True])
def test_supported_import_without_a_complete_bound_uses_sanity(
    setup_case: Case, tmp_path: Path, external: bool
) -> None:
    """Coverage absence and unresolved production references are distinct failures."""
    path, source, _, _ = setup_case
    before = "VALUE = 1\ndef caller():\n    return VALUE\n"
    after = before.replace("VALUE = 1", "VALUE = 2")
    source.write_text(after)
    result = CoverageSelector(
        _DB(file_rows=external),
        tmp_path,
        import_sanity_files={path},
        external_references=lambda _path, names: names & {"VALUE"} if external else set(),
    ).decide([path], {path: _diff(before, after)})
    assert result.ok, result.reason
    assert result.import_sanity_files == {path}


def test_bounded_and_unbounded_import_files_compose(setup_case: Case, tmp_path: Path) -> None:
    path, source, index, stages = setup_case
    before = "VALUE = 1\ndef caller():\n    return VALUE\n"
    source.write_text(before.replace("VALUE = 1", "VALUE = 2"))
    opaque_path = "examples/registration.py"
    (tmp_path / opaque_path).write_text("VALUE = opaque_registration()\n")
    pr = PRInputs(
        [path, opaque_path],
        {
            path: _diff(before, source.read_text()),
            opaque_path: _diff("VALUE = 1\n", (tmp_path / opaque_path).read_text()),
        },
    )
    selector = Selector(stages)
    selector.run(pr, [ImportSanityRule(tmp_path)])
    assert selector.handled == {opaque_path}
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, _DB()
    )
    assert tier is not None, note
    assert tier.sanity_required
    assert tier.detail["import_sanity_files"] == [opaque_path]
    assert tier.removed[("l0_a10", 0)] == {"test_x.py::test_unrelated"}


def test_bounded_import_command_serializes_coverage_without_sanity(
    setup_case: Case,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    path, source, index, stages = setup_case
    before = "VALUE = 1\ndef caller():\n    return VALUE\n"
    source.write_text(before.replace("VALUE = 1", "VALUE = 2"))
    test_db = tmp_path / "tests/integration/test_lists/test-db"
    test_db.mkdir(parents=True)
    (tmp_path / "jenkins").mkdir()
    (tmp_path / "jenkins/L0_Test.groovy").write_text("")
    payload = tmp_path / "input.json"
    payload.write_text(
        json.dumps({"changed_files": [path], "diffs": {path: _diff(before, source.read_text())}})
    )
    from cbts.command import main as command

    cpu = "CPU-Generic-x86-1"
    stages[cpu] = Stage(cpu, "l0_cpu", "x86", 1, 1)
    index.blocks.append(Block("l0_cpu", 0, {}, ["test_cpu.py::test_unrelated"]))

    class CPUDB(_DB):
        def known_by_family(self) -> dict[str, set[str]]:
            return {**super().known_by_family(), "CPU-Generic-x86": {"test_cpu.py::test_unrelated"}}

    monkeypatch.setattr(command.YAMLIndex, "load", lambda _: index)
    monkeypatch.setattr(command, "parse_stages_from_groovy", lambda *a, **k: stages)
    monkeypatch.setattr(command, "build_rules", lambda *a: [ImportSanityRule(tmp_path)])
    monkeypatch.setattr(command, "open_db", lambda _: CPUDB())
    assert _run(_Args(str(payload), False, str(tmp_path), None, None, "fake.db", None, "file")) == 0
    decision = json.loads(capfd.readouterr().out)
    assert decision["scope"] == "coverage"
    assert cpu in decision["affected_stages"]
    assert cpu not in decision["affected_stage_test_counts"]
    assert cpu not in decision["affected_stage_split_counts"]
    assert not decision["sanity_required"]
    assert decision["test_db_dir_override"] == "cbts_test_db"


def test_reference_fallback_keeps_full_sanity_despite_test_list_filter(
    setup_case: Case, tmp_path: Path
) -> None:
    path, source, index, stages = setup_case
    before = "VALUE = 1\ndef caller():\n    return VALUE\n"
    source.write_text(before.replace("VALUE = 1", "VALUE = 2"))
    (tmp_path / "examples/consumer.py").write_text("from examples.helper import VALUE\n")
    list_path = "tests/integration/test_lists/test-db/l0_sanity_check.yml"
    suite = tmp_path / list_path
    suite.parent.mkdir(parents=True)
    old_list = "l0_sanity_check:\n- tests:\n  - unittest/others/test_import_gpu_free.py\n"
    new_list = old_list + f"  - {index.blocks[0].tests[0]}\n"
    suite.write_text(new_list)
    pr = PRInputs(
        [path, list_path],
        {path: _diff(before, source.read_text()), list_path: _diff(old_list, new_list)},
    )
    selector = Selector(stages)
    selector.run(pr, [ImportSanityRule(tmp_path), _TestListRule(index, stages, repo_root=tmp_path)])
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, _DB()
    )
    assert tier is not None, note
    assert tier.sanity_required
    assert tier.detail["import_sanity_files"] == [path]
    assert ("l0_sanity_check", 0) not in tier.removed
