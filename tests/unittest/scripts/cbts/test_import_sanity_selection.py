# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Import sanity composes with the existing runtime coverage policy."""

import difflib
import json
from pathlib import Path

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage, YAMLIndex
from cbts.command.main import (
    Selector,
    _Args,
    _coverage_decline_category,
    _load_pr_inputs,
    _run,
    build_rules,
)
from cbts.coverage.selection.python_change_analysis import (
    analyze_execution_phases,
    analyze_python_changes,
    expanded_import_files,
    import_executed_qualnames,
    qualnames_for_lines,
)
from cbts.coverage.selection.selector import CoverageSelector
from cbts.coverage.tier import apply_coverage_tier
from cbts.rules.base import PRInputs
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
        ("def f(x=1): return x\n", "def f(y=0, x=1): return x\n", {"<module>"}, {"f"}),
        ("def f():\n    return 1\n", "def f():\n    return 2\n", set(), {"f"}),
        ("def f(): return 1\n", "def f(): return 2\n", set(), {"f"}),
        ("def f(): return 1\n", "async def f(): return 1\n", {"<module>"}, {"f"}),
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
            {"f"},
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

    def model_classes_by_family(self, *_args: object) -> dict:
        return {}

    def untrusted_tests(self, *_args: object) -> set[str]:
        return set()


@pytest.fixture
def setup_case(tmp_path: Path) -> Case:
    path = "tensorrt_llm/helper.py"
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


@pytest.mark.parametrize(
    "before, after",
    [
        ("VALUE = 1\n", "VALUE = opaque_registration()\n"),
        (
            "import custom_ops\nfrom ops import old, stable\ndef read(): return old()\n",
            "from ops import stable\nfrom helpers import new\ndef read(): return new()\n",
        ),
        (
            "@register\nclass Plugin: pass\nfrom ops import old, stable\ndef read(): return old()\n",
            "from ops import stable\nfrom helpers import new\ndef read(): return new()\n",
        ),
        (
            "from __future__ import annotations\n\nfrom typing import TYPE_CHECKING, List\n",
            "from typing import TYPE_CHECKING\n",
        ),
        ("from ops import registrations, stable\n", "from ops import stable\n"),
        ("VALUE = 1\n", "from __future__ import annotations\nVALUE = 1\n"),
        (
            "from __future__ import annotations\nfrom typing import TYPE_CHECKING, List\n"
            "from . import sibling\n",
            "from typing import TYPE_CHECKING\nfrom . import sibling\n",
        ),
        (
            "from . import sibling\nfrom ops import registrations, stable\n",
            "from . import sibling\nfrom ops import stable\n",
        ),
        (
            "from . import sibling\nregister()\nfrom ops import old, stable\n",
            "from . import sibling\nfrom ops import new, stable\n",
        ),
        (
            "from typing import (\n    Any,\n    List,\n)\nfrom . import registrations\n",
            "from typing import (\n    Any,\n    Dict,\n    List,\n    Optional)\n",
        ),
        (
            "register()\nfrom ops import old, stable\n",
            "from ops import stable, new\n",
        ),
        (
            "import old as backend\ndef read(): return backend.value\n",
            "import new as backend\ndef read(): return backend.value\n",
        ),
        ("def caller(): return 1\n", "class caller: pass\n"),
        ("@register('old')\nclass C: pass\n", "@register('new')\nclass C: pass\n"),
        ("class Args:\n    size = Field(1)\n", "class Args:\n    size = Field(2)\n"),
        ("if __name__ == '__main__': launch(1)\n", "if __name__ == '__main__': launch(2)\n"),
    ],
)
@pytest.mark.parametrize("runtime_edit", [False, True])
def test_unbounded_definition_keeps_full_run(
    setup_case: Case, tmp_path: Path, before: str, after: str, runtime_edit: bool
) -> None:
    if runtime_edit:
        before += "def caller(): return 1\n"
        after += "def caller(): return 2\n"
    path, source, index, stages = setup_case
    source.write_text(after)
    pr = PRInputs([path], {path: _diff(before, after)})
    selector = Selector(stages)
    assert selector.run(pr, build_rules(index, stages, tmp_path)).scope is None
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, _DB()
    )
    assert tier is None
    assert "import-executed change" in note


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
    assert selector.run(pr, []).scope is None

    class DefaultDB(_DB):
        def tests_touching_func(self, _path: str, name: str) -> set[str]:
            return {"A10-PyTorch-1/test_x.py::test_caller"} if name == qualname else set()

    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, DefaultDB()
    )
    assert tier is not None, note
    assert tier.detail["import_sanity_files"] == [path]
    assert tier.removed == {("l0_a10", 0): {"test_x.py::test_unrelated"}}


@pytest.mark.parametrize("function_rows", [False, True])
def test_mixed_edit_keeps_runtime_function_or_file_coverage(
    setup_case: Case, tmp_path: Path, function_rows: bool
) -> None:
    path, source, index, stages = setup_case
    before = "VALUE = 1\ndef caller():\n    return 1\n"
    source.write_text("VALUE = 2\ndef caller():\n    return 2\n")
    pr = PRInputs([path], {path: _diff(before, source.read_text())})
    selector = Selector(stages)
    assert selector.run(pr, []).scope is None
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
    if function_rows:
        assert tier.removed[("l0_a10", 0)] == {"test_x.py::test_unrelated"}
    else:
        assert not tier.removed  # Default no-data policy remains whole-file.


def test_mixed_edit_without_file_coverage_keeps_sanity_only(
    setup_case: Case, tmp_path: Path
) -> None:
    path, source, index, stages = setup_case
    before = "VALUE = 1\ndef caller():\n    return 1\n"
    source.write_text("VALUE = 2\ndef caller():\n    return 2\n")
    pr = PRInputs([path], {path: _diff(before, source.read_text())})
    selector = Selector(stages)
    selector.run(pr, [])
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, _DB(file_rows=False)
    )
    assert tier is not None, note
    assert tier.detail["import_sanity_files"] == [path]
    assert tier.detail["zero_touch_files"] == [path]
    assert tier.detail["impacted"] == 0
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


@pytest.mark.parametrize("mutation", ["self.value = 2", "global value; value = 2"])
def test_shared_state_keeps_full_sanity_and_direct_hits_without_import_rule(
    setup_case: Case, tmp_path: Path, mutation: str
) -> None:
    path, source, index, stages = setup_case
    path = "examples/helper.py"
    source = tmp_path / path
    source.parent.mkdir()
    after = f"def caller(self):\n    {mutation}\n"
    source.write_text(after)
    pr = PRInputs([path], {path: _diff(after.replace("2", "1"), after)})
    stages["Sanity-1"] = Stage("Sanity-1", "l0_sanity_check", "x86", 1, 1)

    class SanityDB(_DB):
        def known_by_family(self) -> dict[str, set[str]]:
            return {**super().known_by_family(), "Sanity": set(index.blocks[0].tests)}

    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, SanityDB())
    assert tier is not None, note
    assert tier.detail["shared_state_sanity"] == {path: f"{path}::caller (stateful helper)"}
    assert "import_sanity_files" not in tier.detail
    assert "Sanity-1" in tier.affected_stages
    assert ("l0_sanity_check", 0) not in tier.removed
    assert tier.removed == {("l0_a10", 0): {"test_x.py::test_unrelated"}}


def test_existing_local_class_requires_full_run(setup_case: Case, tmp_path: Path) -> None:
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
    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, _DB())
    assert tier is None
    assert _coverage_decline_category(note) == "local_class"


def test_removed_definition_retains_old_runtime_rows(setup_case: Case, tmp_path: Path) -> None:
    path, source, index, stages = setup_case
    before = "def caller(): return 1\ndef other(): return 2\n"
    source.write_text("def other(): return 2\n")
    pr = PRInputs([path], {path: _diff(before, source.read_text())})
    selector = Selector(stages)
    selector.run(pr, [])
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, _DB()
    )
    assert tier is not None, note
    assert tier.removed[("l0_a10", 0)] == {"test_x.py::test_unrelated"}


@pytest.mark.parametrize("with_import", [False, True])
def test_cpu_and_gpu_list_edits_cannot_mask_unbounded_import(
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
    stage_config = tmp_path / "jenkins/scripts/test_stage_configs.json"
    stage_config.parent.mkdir()
    stage_config.write_text(
        json.dumps(
            {
                "configs": [
                    {
                        "name": "CPU-Generic-x86",
                        "arch": "x86",
                        "platform": "cpu",
                        "testDB": "l0_cpu",
                        "splits": 2,
                    },
                    {
                        "name": "A10-PyTorch",
                        "arch": "x86",
                        "platform": "a10",
                        "testDB": "l0_a10",
                        "splits": 1,
                    },
                ]
            }
        )
    )
    payload = tmp_path / "input.json"
    payload.write_text(json.dumps({"changed_files": list(diffs), "diffs": diffs}))
    assert _run(_Args(str(payload), False, str(tmp_path), None, None, None, None, "file")) == 0
    decision = json.loads(capfd.readouterr().out)
    if with_import:
        assert decision["scope"] is None
        return
    cpu = {"CPU-Generic-x86-1", "CPU-Generic-x86-2"}
    assert set(decision["affected_stages"]) == cpu | {"A10-PyTorch-1"}
    filtered = set(decision["affected_stages"])
    assert decision["affected_stage_test_counts"] == dict.fromkeys(filtered, 1)
    assert decision["affected_stage_split_counts"] == dict.fromkeys(filtered, 1)
    override = tmp_path / decision["test_db_dir_override"]
    assert (override / "l0_cpu.yml").exists()
    assert "test_original" not in (override / "l0_a10.yml").read_text()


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
    result = selector.run(pr, [])
    assert result.scope is None  # The rule cannot replace a reliable bound with sanity.
    assert not selector.handled
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, ConsumerDB()
    )
    assert tier is not None, note
    assert "import_sanity_files" not in tier.detail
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
    opaque_path = "tensorrt_llm/registration.py"
    (tmp_path / opaque_path).write_text("VALUE = opaque_registration()\n")
    pr = PRInputs(
        [path, opaque_path],
        {
            path: _diff(before, source.read_text()),
            opaque_path: _diff("VALUE = 1\n", (tmp_path / opaque_path).read_text()),
        },
    )
    selector = Selector(stages)
    selector.run(pr, [])
    assert not selector.handled
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, _DB()
    )
    assert tier is None
    assert opaque_path in note


def test_bounded_import_command_keeps_package_sanity(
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
    stage_config = tmp_path / "jenkins/scripts/test_stage_configs.json"
    stage_config.parent.mkdir()
    stage_config.write_text("{}")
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
    monkeypatch.setattr(command, "parse_stages", lambda *a, **k: stages)
    monkeypatch.setattr(command, "build_rules", lambda *a: [])
    monkeypatch.setattr(command, "open_db", lambda _: CPUDB())
    assert _run(_Args(str(payload), False, str(tmp_path), None, None, "fake.db", None, "file")) == 0
    decision = json.loads(capfd.readouterr().out)
    assert decision["scope"] == "coverage"
    assert cpu in decision["affected_stages"]
    assert cpu not in decision["affected_stage_test_counts"]
    assert cpu not in decision["affected_stage_split_counts"]
    assert decision["sanity_required"]
    assert decision["test_db_dir_override"] == "cbts_test_db"


def test_reference_fallback_keeps_full_sanity_despite_test_list_filter(
    setup_case: Case, tmp_path: Path
) -> None:
    path, source, index, stages = setup_case
    before = "VALUE = 1\ndef caller():\n    return VALUE\n"
    source.write_text(before.replace("VALUE = 1", "VALUE = 2"))
    (tmp_path / "tensorrt_llm/consumer.py").write_text("from tensorrt_llm.helper import VALUE\n")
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
    selector.run(pr, [_TestListRule(index, stages, repo_root=tmp_path)])
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, _DB()
    )
    assert tier is not None, note
    assert tier.detail["import_sanity_files"] == [path]
    assert tier.removed[("l0_a10", 0)] == {"test_x.py::test_unrelated"}


@pytest.mark.parametrize(
    "old, new",
    [
        ("def caller(value):", "def caller(value, /):"),
        ("def caller(row, col):", "def caller(col, row):"),
        ("def caller(value, other):", "def caller(value):"),
        ("def caller(value):", "def caller(*, value):"),
        ("def caller(value):", "async def caller(value):"),
        ("@first\ndef caller(value):", "@second\ndef caller(value):"),
        ("def caller(value: int):", "def caller(value: float):"),
    ],
)
def test_signature_keeps_callers(setup_case: Case, tmp_path: Path, old: str, new: str) -> None:
    path, source, index, stages = setup_case
    body = "\n    return 1\n"
    source.write_text(new + body)
    pr = PRInputs([path], {path: _diff(old + body, new + body)})
    selector = Selector(stages)
    assert selector.run(pr, build_rules(index, stages, tmp_path)).scope is None
    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, _DB()
    )
    assert tier is not None, note
    assert tier.removed == {("l0_a10", 0): {"test_x.py::test_unrelated"}}


def test_property_getter_signature_survives_repeated_name() -> None:
    before = (
        "class C:\n    @property\n    def size(self): return 1\n"
        "    @size.setter\n    def size(self, value): pass\n"
    )
    after = before.replace("size(self):", "size(self) -> int:")
    assert analyze_execution_phases(after, before).runtime_qualnames == {"C.size"}


def test_moved_block_keeps_both_methods(setup_case: Case, tmp_path: Path) -> None:
    path, source, index, stages = setup_case
    header = "class Runner:\n    def prepare(self):\n        self.ready = True\n"
    block = "        self.a()\n        self.b()\n        self.c()\n"
    launch = "    def launch(self):\n        self.start()\n"
    before, after = header + block + launch, header + launch + block
    source.write_text(after)
    pr = PRInputs([path], {path: _diff(before, after)})
    selector = Selector(stages)
    assert selector.run(pr, []).scope is None

    class Methods(_DB):
        def tests_touching_func(self, _path: str, name: str) -> set[str]:
            entries = {"Runner.prepare": "test_caller", "Runner.launch": "test_unrelated"}
            return {"A10-PyTorch-1/test_x.py::" + entries[name]} if name in entries else set()

        def tests_touching_file(self, _path: str) -> set[str]:
            return set()

    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, Methods()
    )
    assert tier is not None, note
    assert not tier.removed


def test_cached_local_class_declines_even_with_method_hits(
    setup_case: Case, tmp_path: Path
) -> None:
    path, source, index, stages = setup_case
    before = (
        "@lru_cache(maxsize=1)\ndef caller():\n    class Local:\n"
        "        tile = 8\n        def run(self): return self.tile\n    return Local\n"
    )
    after = before.replace("tile = 8", "tile = 16")
    source.write_text(after)
    pr = PRInputs([path], {path: _diff(before, after)})

    class Cached(_DB):
        def tests_touching_func(self, path: str, name: str) -> set[str]:
            if name == "caller.<locals>.Local.run":
                return {"A10-PyTorch-1/test_x.py::test_unrelated"}
            return super().tests_touching_func(path, name)

    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, Cached())
    assert tier is None
    assert "function-local class" in note


@pytest.mark.parametrize("rename", [False, True])
def test_missing_module_declines_even_with_old_hits_and_importers(
    setup_case: Case, tmp_path: Path, rename: bool
) -> None:
    path, source, index, stages = setup_case
    old = "tensorrt_llm/old.py"
    before = "from .core import run\n"
    after = "from .core import launch\n" if rename else ""
    patch = _diff(before, after)
    paths = [old]
    if rename:
        paths.append(path)
        source.write_text(after)
    payload = tmp_path / "inputs.json"
    payload.write_text(json.dumps({"changed_files": paths, "diffs": dict.fromkeys(paths, patch)}))
    pr = _load_pr_inputs(payload, tmp_path)
    importer = tmp_path / "tests/integration/defs/test_x.py"
    importer.parent.mkdir(parents=True)
    importer.write_text("from tensorrt_llm.old import run\n")
    selector = Selector(stages)
    assert selector.run(pr, build_rules(index, stages, tmp_path)).scope is None
    assert not selector.handled

    class Moved(_DB):
        def tests_touching_file(self, file: str) -> set[str]:
            return {"A10-PyTorch-1/test_x.py::test_caller"} if file == old else set()

    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, index, tmp_path, Moved()
    )
    assert tier is None, note


@pytest.mark.parametrize(
    "path, line",
    [
        ("tests/integration/defs/conftest.py", "@pytest.fixture(scope='module', name='old')"),
        ("cpp/kernels/python/generate_kernels.py", "TAG = register('old')"),
        ("tests/unittest/test_math.py", "@pytest.mark.parametrize('x', ['old'])"),
        ("tensorrt_llm/_torch/disaggregation/testing/helper.py", "TAG = register('old')"),
        ("tensorrt_llm/helper.py", "import pytest as pt\n@pt.fixture(name='old')"),
    ],
)
def test_sanity_excludes_test_and_build_code(tmp_path: Path, path: str, line: str) -> None:
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    before = line + "\ndef f(): pass\n"
    source.write_text(before.replace("old", "new"))
    result = CoverageSelector(_DB(), tmp_path, allow_import_sanity=True).decide(
        [path], {path: _diff(before, source.read_text())}
    )
    assert not result.ok


@pytest.mark.parametrize(
    "hook", ["pytest_configure", "pytest_generate_tests", "pytest_collection_modifyitems"]
)
@pytest.mark.parametrize("header", [False, True])
def test_global_hook_declines_even_with_sanity(tmp_path: Path, hook: str, header: bool) -> None:
    path = "tests/test_common/plugin.py"
    before = f"def {hook}(config):\n    configure(config)\n"
    after = "@hookimpl\n" + before if header else before.replace("    configure(", "    setup(")
    result = CoverageSelector(
        _DB(),
        tmp_path,
        read_source=lambda _: after,
        allow_shared_state_sanity=True,
        import_sanity_files={path},
    ).decide([path], {path: _diff(before, after)})
    assert not result.ok
    assert "pytest session/collection hook" in result.reason


def test_rename_since_collection_keeps_old_rows(setup_case: Case, tmp_path: Path) -> None:
    path, source, index, stages = setup_case
    old = "tensorrt_llm/previous.py"
    before = "def caller():\n    return 1\n"
    metadata = {"renames": {path: old}, "include": ["tensorrt_llm/*.py"]}
    source.write_text(before.replace("1", "2"))
    pr = PRInputs([path], {path: _diff(before, source.read_text())})

    class History(_DB):
        def file_has_touch_rows(self, file: str) -> bool:
            return file == old

        def tests_touching_file(self, file: str) -> set[str]:
            return {"A10-PyTorch-1/test_x.py::test_caller"} if file == old else set()

    tier, note = apply_coverage_tier(
        pr, [], set(), stages, index, tmp_path, History(), collection_paths=metadata
    )
    assert tier is not None, note
    assert tier.detail["coverage_previous_paths"] == {path: old}
    assert tier.removed == {("l0_a10", 0): {"test_x.py::test_unrelated"}}


def test_unbounded_helper_import_keeps_file_and_test_importers(
    setup_case: Case, tmp_path: Path
) -> None:
    _, _, index, stages = setup_case
    path = "tests/test_common/helper.py"
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = make_value()\n")
    consumer = tmp_path / "tests/integration/defs/test_x.py"
    consumer.parent.mkdir(parents=True)
    consumer.write_text("from test_common.helper import VALUE\n")
    pr = PRInputs([path], {path: _diff("VALUE = 1\n", source.read_text())})

    class Helper(_DB):
        def tests_touching_file(self, file: str) -> set[str]:
            return {"A10-PyTorch-1/test_other.py::test_file_hit"}

        def known_by_family(self) -> dict[str, set[str]]:
            return {
                "A10-PyTorch": {
                    "test_x.py::test_caller",
                    "test_other.py::test_file_hit",
                    "test_extra.py::test_extra",
                }
            }

    index.blocks[1].tests = sorted(Helper().known_by_family()["A10-PyTorch"])
    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, Helper())
    assert tier is not None, note
    assert tier.removed == {("l0_a10", 0): {"test_extra.py::test_extra"}}


def test_removed_function_keeps_old_hits_after_move(setup_case: Case, tmp_path: Path) -> None:
    path, source, _, _ = setup_case
    before = "def first():\n    begin()\ndef caller():\n    step()\n"
    after = "def first():\n    begin()\n    step()\n"
    source.write_text(after)
    result = CoverageSelector(
        _DB(), tmp_path, import_sanity_files={path}, no_data_policy="ignore"
    ).decide([path], {path: _diff(before, after)})
    assert result.ok
    assert result.impacted == {"A10-PyTorch": {"test_x.py::test_caller"}}


def test_import_phase_failure_identifies_file(setup_case: Case, tmp_path: Path) -> None:
    path, source, _, stages = setup_case
    source.write_text("VALUE = 3\n")
    pr = PRInputs([path], {path: _diff("VALUE = 1\n", "VALUE = 2\n")})
    tier, note = apply_coverage_tier(pr, [], set(), stages, setup_case[2], tmp_path, _DB())
    assert tier is None
    assert f"import phase unknown: {path}: missing pre-image" in note


@pytest.mark.parametrize("via_helper", [False, True])
def test_unresolved_helper_reaching_collection_hook_declines(
    tmp_path: Path, via_helper: bool
) -> None:
    path = "tests/test_common/magic_import.py"
    module = tmp_path / path
    module.parent.mkdir(parents=True)
    before = "_SELF_FILE = realpath(__file__)\nclass MagicFinder: pass\n"
    after = before.replace("__file__", "'different'")
    module.write_text(after)
    dependency = "from test_common.magic_import import MagicFinder\n"
    if via_helper:
        (module.parent / "relay.py").write_text(dependency)
        dependency = "from test_common.relay import MagicFinder\n"
    (module.parent / "hooks.py").write_text(
        dependency + "def pytest_configure(config): MagicFinder.install()\n"
    )
    result = CoverageSelector(_DB(), tmp_path, allow_shared_state_sanity=True).decide(
        [path], {path: _diff(before, after)}
    )
    assert not result.ok
    assert "pytest session/collection hook" in result.reason


@pytest.mark.parametrize("metadata", [None, {}, {"renames": {}, "include": ["examples/*.py"]}])
def test_no_rows_require_historical_scope_in_ci(
    setup_case: Case, tmp_path: Path, metadata: dict | None
) -> None:
    path, source, index, stages = setup_case
    source.write_text("def caller(): return 2\n")
    pr = PRInputs([path], {path: _diff("def caller(): return 1\n", source.read_text())})
    tier, note = apply_coverage_tier(
        pr,
        [],
        set(),
        stages,
        index,
        tmp_path,
        _DB(file_rows=False),
        collection_paths=metadata,
        require_collection_paths=True,
    )
    assert tier is None
    assert _coverage_decline_category(note) in {"outside_collection", "collection_paths"}


@pytest.mark.parametrize(
    "before, after, decline",
    [
        (
            "NUM_ACC = 2\ndef f():\n    class C: x = NUM_ACC\n",
            "NUM_ACC = 3\ndef f():\n    class C: x = NUM_ACC\n",
            True,
        ),
        ("def f():\n    class C: pass\n", "def f():\n    pass\n", True),
        (
            "def f():\n    class C:\n        'old'\n        x = 1\n",
            "def f():\n    class C:\n        'new'\n        x = 1\n",
            False,
        ),
        ("def f():\n    pass\n", "def f():\n    class C: pass\n", False),
    ],
)
def test_local_class_boundaries(
    setup_case: Case, tmp_path: Path, before: str, after: str, decline: bool
) -> None:
    path, source, index, stages = setup_case
    source.write_text(after)
    pr = PRInputs([path], {path: _diff(before, after)})
    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, _DB())
    assert (tier is None) == decline, note
    if decline:
        assert _coverage_decline_category(note) == "local_class"


def test_integration_reference_keeps_registered_cases(setup_case: Case, tmp_path: Path) -> None:
    path, source, index, stages = setup_case
    source.write_text("BAD_PAGE_INDEX = -2\n")
    consumer = tmp_path / "tests/integration/defs/llmapi/test_connector.py"
    consumer.parent.mkdir(parents=True)
    consumer.write_text("from tensorrt_llm.helper import BAD_PAGE_INDEX\n")
    pr = PRInputs([path], {path: _diff("BAD_PAGE_INDEX = -1\n", source.read_text())})
    entry = "llmapi/test_connector.py::test_connect[tp4]"

    class Connector(_DB):
        def known_by_family(self) -> dict[str, set[str]]:
            return {"A10-PyTorch": {entry, "test_x.py::test_unrelated"}}

    index.blocks[1].tests = sorted(Connector().known_by_family()["A10-PyTorch"])
    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, Connector())
    assert tier is not None, note
    assert tier.removed == {("l0_a10", 0): {"test_x.py::test_unrelated"}}
    consumer.rename(consumer.parent / "conftest.py")
    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, Connector())
    assert tier is None
    assert _coverage_decline_category(note) == "test_reference"


def test_zero_touch_keeps_collection_imports(setup_case: Case, tmp_path: Path) -> None:
    _, _, index, stages = setup_case
    path = "tests/test_common/helper.py"
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    source.write_text("def build(): return 2\n")
    consumer = tmp_path / "tests/integration/defs/test_x.py"
    consumer.parent.mkdir(parents=True)
    consumer.write_text("from test_common.helper import build\nVALUE = build()\n")
    pr = PRInputs([path], {path: _diff("def build(): return 1\n", source.read_text())})
    index.blocks[1].tests.append("test_z.py::test_other")

    class CollectionDB(_DB):
        def known_by_family(self) -> dict[str, set[str]]:
            return {"A10-PyTorch": set(index.blocks[1].tests)}

    tier, note = apply_coverage_tier(
        pr, [], set(), stages, index, tmp_path, CollectionDB(file_rows=False)
    )
    assert tier is not None, note
    assert tier.removed == {("l0_a10", 0): {"test_z.py::test_other"}}


def test_helper_in_fixture_without_collection_hook_keeps_coverage(tmp_path: Path) -> None:
    path = "tests/test_common/helper.py"
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = factory(2)\n")
    consumer = tmp_path / "tests/unittest/serve/conftest.py"
    consumer.parent.mkdir(parents=True)
    consumer.write_text(
        "import pytest\n@pytest.fixture\ndef env():\n    from test_common.helper import VALUE\n    return VALUE\n"
    )
    result = CoverageSelector(_DB(), tmp_path, allow_shared_state_sanity=True).decide(
        [path], {path: _diff("VALUE = factory(1)\n", source.read_text())}
    )
    assert result.ok, result.reason


@pytest.mark.parametrize(
    "before, after, provider",
    [
        (
            "from .lib import ops_mod, stable\ndef caller(): return ops_mod.foo()\n",
            "from .lib import stable\nfrom .lib.helpers import new\ndef caller(): return new()\n",
            "",
        ),
        (
            "from .lib import ops_mod, stable\ndef caller(): return ops_mod.foo()\n",
            "from .lib import new, stable\ndef caller(): return new()\n",
            "def __getattr__(name): return load(name)\n",
        ),
        (
            "from .lib import ops_mod\nfrom .lib import stable\n",
            "from .lib import stable, new\n",
            "",
        ),
    ],
)
def test_removed_dynamic_import_requires_full_run(
    setup_case: Case, tmp_path: Path, before: str, after: str, provider: str
) -> None:
    path, source, index, stages = setup_case
    package = source.parent / "lib"
    package.mkdir()
    (package / "__init__.py").write_text("stable = 1\ndef new(): return 2\n" + provider)
    if not provider:
        (package / "ops_mod.py").write_text("register()\n")
    (package / "helpers.py").write_text("def new(): return 2\n")
    source.write_text(after)
    pr = PRInputs([path], {path: _diff(before, after)})
    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, _DB())
    assert tier is None
    assert "ops_mod" in note


@pytest.mark.parametrize(
    "provider, accepted",
    [
        ("class Params: pass\n", True),
        ("def __getattr__(name): return load(name)\n", False),
        ("", False),
    ],
)
def test_annotation_import_requires_static_class(
    setup_case: Case, tmp_path: Path, provider: str, accepted: bool
) -> None:
    path, source, index, stages = setup_case
    package = source.parent / "lib"
    package.mkdir()
    (package / "__init__.py").write_text("class Base: pass\n" + provider)
    if not provider:
        (package / "Params.py").write_text("register()\n")
    before = "from .lib import Base\ndef caller(): return 1\n"
    after = "from .lib import Base, Params\ndef caller(x: Params): return 2\n"
    source.write_text(after)
    pr = PRInputs([path], {path: _diff(before, after)})
    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, _DB())
    assert (tier is not None) == accepted, note
    if tier is not None:
        assert tier.removed == {("l0_a10", 0): {"test_x.py::test_unrelated"}}


@pytest.mark.parametrize(
    "before, after, allowed",
    [
        (
            "from lib import Base\n",
            "from lib import Base, Params\ndef check(x: Params): pass\n",
            True,
        ),
        (
            "from __future__ import annotations\n",
            "from __future__ import annotations\nfrom collections.abc import Callable\n"
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import helper\n"
            "def check(x: Callable[[], str]): pass\n",
            True,
        ),
        (
            "from lib import Base\n",
            "from lib import Base, Params\ndef check(x: Params): return Params()\n",
            False,
        ),
        (
            "from lib import Base\ndef read(): return Params\n",
            "from lib import Base, Params\ndef check(x: Params): pass\n",
            False,
        ),
        (
            "from lib import Params\n",
            "from other import Params\ndef check(x: Params): pass\n",
            False,
        ),
        ("__all__ = ['old']\n", "__all__ = ['old', 'caller']\n", True),
        ("__all__ = ['old']\n", "__all__ = ['caller']\n", False),
        ("class C:\n    x = 1\n", "class C:\n    x = 1\n    _new: factory() = False\n", False),
        ("class C:\n    x = 1\n", "class C:\n    x = 1\n    _new: bool = False\n", True),
        ("class C:\n    _x: bool = True\n", "class C:\n    _x: bool = False\n", False),
    ],
)
def test_mixed_declaration_effects(before: str, after: str, allowed: bool) -> None:
    phases = analyze_execution_phases(after + "def caller(): return 1\n", before)
    assert phases.changed_import_effects is not allowed


def test_external_caller_cannot_hide_a_test_reference(tmp_path: Path) -> None:
    path = "tensorrt_llm/example.py"
    source = (
        "VALUE = 2\ndef helper(): return VALUE\n"
        "def a_production(): return helper()\ndef z_test(): return helper()\n"
    )
    refs = {"a_production": {"tensorrt_llm/consumer.py"}, "z_test": {"tests/conftest.py"}}
    result = CoverageSelector(
        _DB(),
        tmp_path,
        read_source=lambda _: source,
        allow_import_sanity=True,
        external_reference_paths=lambda _, names: {
            name: refs[name] for name in names & refs.keys()
        },
    ).decide([path], {path: _diff(source.replace("2", "1"), source)})
    assert not result.ok
    assert "unbounded test reference" in result.reason


_CACHED = """import functools
@functools.cache
def lookup(key):
    return key
"""
_FORWARDED = '''import functools
@functools.cache
def lookup_cached(device, key):
    return key

def lookup(key):
    """Look up the current device."""
    return lookup_cached(current_device(), key)

lookup.cache_clear = lookup_cached.cache_clear
'''


@pytest.mark.parametrize(
    ("imports", "decorator", "method"),
    [
        ("import functools", "functools.cache", "cache_clear"),
        ("import functools as ft", "ft.lru_cache(maxsize=None)", "cache_info"),
        ("from functools import lru_cache as memo", "memo", "cache_parameters"),
    ],
)
def test_cache_forwarding_verifies_stdlib_decorator(
    imports: str, decorator: str, method: str
) -> None:
    before, after = [
        source.replace("import functools", imports)
        .replace("functools.cache", decorator)
        .replace("cache_clear", method)
        for source in (_CACHED, _FORWARDED)
    ]
    phases = analyze_execution_phases(after, before)
    assert phases.forwards_cache_methods
    assert not phases.changed_import_effects
    assert phases.runtime_qualnames == {"lookup", "lookup_cached"}


@pytest.mark.parametrize(
    "after",
    [
        _FORWARDED.replace("import functools", "import custom as functools"),
        _FORWARDED.replace("import functools", "import functools\nfunctools = proxy"),
        _FORWARDED.replace("import functools", "import functools\nfunctools.cache = register"),
        _FORWARDED.replace("@functools.cache", "@functools.lru_cache(maxsize=compute())"),
        _FORWARDED.replace("return lookup_cached(", "return other("),
        _FORWARDED.replace("device, key):", "device, key=register()):"),
        _FORWARDED.replace("device, key):", "device: register(), key):"),
        _FORWARDED.replace("def lookup(key):", "def lookup(key) -> register():"),
        _FORWARDED.replace("lookup_cached.cache_clear", "lookup_cached.cache_info"),
        _FORWARDED.replace("cache_clear", "callback"),
        _FORWARDED.replace("lookup.cache_clear =", "other.cache_clear ="),
        _FORWARDED.replace("def lookup(key)", "@decorator\ndef lookup(key)"),
        _FORWARDED + "register(lookup)\n",
        _FORWARDED + "lookup_cached = proxy\n",
        _FORWARDED + "lookup.cache_clear = proxy\n",
    ],
)
def test_unverified_cache_forwarding_requires_full_run(
    setup_case: Case, tmp_path: Path, after: str
) -> None:
    path, source, _, _ = setup_case
    source.write_text(after)
    result = CoverageSelector(_DB(), tmp_path, allow_import_sanity=True).decide(
        [path], {path: _diff(_CACHED, after)}
    )
    assert not result.ok
    assert "import-executed change" in result.reason


def test_cache_forwarding_preserves_file_importer_and_control_tests(
    setup_case: Case, tmp_path: Path
) -> None:
    path, source, _, _ = setup_case
    source.write_text(_FORWARDED)
    (source.parent / "consumer.py").write_text("from .helper import lookup\n")
    test_dir = tmp_path / "tests/integration/defs"
    test_dir.mkdir(parents=True)
    (test_dir / "test_clear.py").write_text(
        "from tensorrt_llm.helper import lookup\nlookup.cache_clear()\n"
    )
    (test_dir / "test_consumer.py").write_text("import tensorrt_llm.consumer\n")

    class CacheDB(_DB):
        def known_by_family(self) -> dict[str, set[str]]:
            return {
                "A10-PyTorch": {
                    f"test_{key}.py::test_run"
                    for key in ("local", "caller", "clear", "consumer", "other")
                }
            }

        def tests_touching_file(self, file: str) -> set[str]:
            name = {path: "local", "tensorrt_llm/consumer.py": "caller"}[file]
            return {f"A10-PyTorch-1/test_{name}.py::test_run"}

    diffs = {path: _diff(_CACHED, _FORWARDED)}
    db = CacheDB()
    result = CoverageSelector(
        db, tmp_path, allow_import_sanity=True, no_data_policy="ignore"
    ).decide([path], diffs)
    assert result.ok, result.reason
    assert result.expanded_import_files == {path: "cache method forwarding"}
    assert result.import_sanity_files == {path}
    assert result.impacted["A10-PyTorch"] == db.known_by_family()["A10-PyTorch"] - {
        "test_other.py::test_run"
    }
    assert not CoverageSelector(db, tmp_path).decide([path], diffs).ok
    (test_dir / "conftest.py").write_text("from tensorrt_llm.helper import lookup\n")
    result = CoverageSelector(db, tmp_path, allow_import_sanity=True).decide([path], diffs)
    assert not result.ok
    assert "unbounded test reference" in result.reason


_KERNEL = """import cutlass.cute as dsl
class Tile:
    @dsl.kernel
    def launch(self):
        return 1
"""
_PREFIX = "Tile.launch.set_name_prefix(Tile.__name__, remove_cutlass_symbol=True, keep_mangled_name=False)\n"


def test_launcher_chain_keeps_registered_scripts_and_stops_at_cycles(tmp_path: Path) -> None:
    from cbts.coverage.selection.pytest_change_analysis import PytestImpactIndex

    root = tmp_path / "tests/unittest"
    root.mkdir(parents=True)
    (root / "_test_worker.py").write_text("script = 'test_outer.py'\n")
    (root / "test_inner.py").write_text("script = 'jobs/_test_worker.py'\n")
    (root / "test_outer.py").write_text("script = 'test_inner.py'\n")
    (root / "test_other.py").write_text("# test_inner.py\nscript = 'other_test_inner.py'\n")
    index = PytestImpactIndex(tmp_path)
    assert index.test_consumers({"tests/unittest/_test_worker.py"}, require_tests=True) == {
        "tests/unittest/_test_worker.py",
        "tests/unittest/test_inner.py",
        "tests/unittest/test_outer.py",
    }


@pytest.mark.parametrize("rank_script", ["_rank.py", "_test_rank.py", "test_rank.py"])
def test_expanded_import_preserves_file_importer_and_test_hits(
    setup_case: Case, tmp_path: Path, rank_script: str
) -> None:
    path, source, index, stages = setup_case
    after = _KERNEL.replace("return 1", "return 2") + _PREFIX
    source.write_text(after)
    (source.parent / "runner.py").write_text("from .helper import Tile\n")
    test_dir = tmp_path / "tests/integration/defs"
    test_dir.mkdir(parents=True)
    (test_dir / "test_direct.py").write_text("import tensorrt_llm.helper\n")
    (test_dir / "test_indirect.py").write_text("from tensorrt_llm.runner import run\n")
    (test_dir / rank_script).write_text("from tensorrt_llm.runner import run\n")
    (test_dir / "test_multi.py").write_text(f"launcher = path.with_name({rank_script!r})\n")
    entries = {
        f"test_{name}.py::test_run"
        for name in ("local", "runner", "direct", "indirect", "multi", "other")
    }
    if rank_script == "test_rank.py":
        entries.add("test_rank.py::test_run")
    index.blocks[1].tests = sorted(entries)

    class FileDB(_DB):
        def known_by_family(self) -> dict[str, set[str]]:
            return {"A10-PyTorch": entries}

        def tests_touching_file(self, file: str) -> set[str]:
            name = {path: "local", "tensorrt_llm/runner.py": "runner"}[file]
            return {f"A10-PyTorch-1/test_{name}.py::test_run"}

    pr = PRInputs([path], {path: _diff(_KERNEL, after)})
    tier, note = apply_coverage_tier(
        pr, [], set(), stages, index, tmp_path, FileDB(), no_data_policy="ignore"
    )
    assert tier is not None, note
    assert tier.detail["expanded_import_files"] == {path: "kernel prefix"}
    assert tier.removed == {("l0_a10", 0): {"test_other.py::test_run"}}
    indirect = test_dir / "test_indirect.py"
    indirect.write_text("from tensorrt_llm.runner import run\ndef pytest_configure(config): pass\n")
    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, FileDB())
    assert tier is None
    assert "pytest session/collection hook" in note
    indirect.write_text("from tensorrt_llm.runner import run\n")
    (tmp_path / "tests/conftest.py").write_text("from tensorrt_llm.helper import Tile\n")
    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, FileDB())
    assert tier is None
    assert "unbounded test reference" in note


@pytest.mark.parametrize(
    "before, extra",
    [
        (_KERNEL, _PREFIX.replace("Tile.__name__", "Other.__name__")),
        (_KERNEL, _PREFIX.replace("False", "True")),
        (_KERNEL.replace("cutlass.cute", "other"), _PREFIX),
        (_KERNEL.replace("@dsl.kernel", "@dsl.jit"), _PREFIX),
        (_KERNEL, _PREFIX + "register(Tile)\n"),
        (_KERNEL, _PREFIX + "from side_effects import registration\n"),
        (_KERNEL, _PREFIX.replace("Tile.launch", "Tile.other")),
        (_KERNEL + "Tile = proxy\n", _PREFIX),
    ],
)
def test_kernel_prefix_requires_verified_call(before: str, extra: str) -> None:
    after = before.replace("return 1", "return 2") + extra
    assert not expanded_import_files({"pkg/ops.py": (before, after)})


def test_mixed_dataclass_edit_preserves_consumer_tests(setup_case: Case, tmp_path: Path) -> None:
    path, source, index, stages = setup_case
    before = (
        "from dataclasses import dataclass\n@dataclass\nclass Options:\n"
        "    size: int = 1\n    def value(self): return 1\n"
    )
    after = before.replace("return 1", "return 2") + "    cache: bool = False\n"
    source.write_text(after)
    reader = "tensorrt_llm/reader.py"
    (tmp_path / reader).write_text(
        "from dataclasses import asdict\nfrom .helper import Options\n"
        "def payload(): return asdict(Options())\n"
    )
    test_dir = tmp_path / "tests/integration/defs"
    test_dir.mkdir(parents=True)
    (test_dir / "test_reader.py").write_text(
        "from tensorrt_llm.reader import payload\n"
        "def test_schema(): assert payload() == {'size': 1}\n"
    )
    entries = {
        "test_local.py::test_value",
        "test_payload.py::test_payload",
        "test_reader.py::test_schema",
        "test_other.py::test_run",
    }
    index.blocks[1].tests = sorted(entries)

    class DataclassDB(_DB):
        def known_by_family(self) -> dict[str, set[str]]:
            return {"A10-PyTorch": entries}

        def tests_touching_func(self, file: str, name: str) -> set[str]:
            if file == path and name == "Options.value":
                return {"A10-PyTorch-1/test_local.py::test_value"}
            return set()

        def tests_touching_file(self, file: str) -> set[str]:
            hits = {
                path: "test_local.py::test_value",
                reader: "test_payload.py::test_payload",
            }
            return {f"A10-PyTorch-1/{hits[file]}"} if file in hits else set()

    pr = PRInputs([path], {path: _diff(before, after)})
    tier, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, DataclassDB())
    assert tier is not None, note
    assert tier.removed == {("l0_a10", 0): {"test_other.py::test_run"}}
    assert tier.detail["expanded_import_files"] == {path: "dataclass fields"}


def test_expanded_dataclass_only_accepts_appended_constant_fields() -> None:
    before = (
        "from dataclasses import dataclass as record\n@record\nclass Options:\n    size: int = 1\n"
    )
    after = before + "    cache: bool = False\n"
    assert expanded_import_files({"pkg/a.py": (before, after)}) == {"pkg/a.py": "dataclass fields"}
    for invalid in (
        after.replace("False", "factory()"),
        after.replace("size: int = 1", "size: int = 2"),
        after.replace("dataclasses", "custom"),
        after + "    cache: int = 1\n",
    ):
        assert not expanded_import_files({"pkg/a.py": (before, invalid)})


def test_verified_class_move_keeps_original_coverage(tmp_path: Path) -> None:
    old, new = "tensorrt_llm/config.py", "tensorrt_llm/options.py"
    original = "from lib import Base\nSIZE = 2 * 3\nclass Options(Base):\n    def size(self): return SIZE\n"
    shim = "from tensorrt_llm.options import Options, SIZE\n__all__ = ['SIZE', 'Options']\n"
    target = original + "def load(): return Options()\n"
    (tmp_path / old).parent.mkdir()
    (tmp_path / old).write_text(shim)
    (tmp_path / new).write_text(target)

    class MoveDB(_DB):
        def file_has_touch_rows(self, file: str) -> bool:
            return file == old

        def tests_touching_file(self, file: str) -> set[str]:
            return {"A10-PyTorch-1/test_x.py::test_caller"} if file == old else set()

    selector = CoverageSelector(
        MoveDB(), tmp_path, allow_import_sanity=True, no_data_policy="ignore"
    )
    diffs = {old: _diff(original, shim), new: _diff("", target)}
    result = selector.decide([new, old], diffs)
    assert result.ok, result.reason
    assert result.expanded_import_files == dict.fromkeys([new, old], "re-exported declarations")
    assert result.impacted == {"A10-PyTorch": {"test_x.py::test_caller"}}
    relative = shim.replace("tensorrt_llm.options", ".options")
    assert (
        expanded_import_files({old: (original, relative), new: ("", target)})
        == result.expanded_import_files
    )
    for changed in (
        target.replace("return SIZE", "return 0"),
        target.replace("from lib", "from other"),
        target + "register(Options)\n",
        "from side_effects import register\n" + target,
        target.replace("def load()", "def load(x=factory())"),
    ):
        (tmp_path / new).write_text(changed)
        result = selector.decide([old, new], {old: diffs[old], new: _diff("", changed)})
        assert not result.ok, changed


def test_expanded_import_requires_coverage_for_each_source(tmp_path: Path) -> None:
    paths = ["tensorrt_llm/first.py", "tensorrt_llm/second.py"]
    after = _KERNEL.replace("return 1", "return 2") + _PREFIX
    (tmp_path / "tensorrt_llm").mkdir()
    for path in paths:
        (tmp_path / path).write_text(after)

    class PartialDB(_DB):
        def tests_touching_file(self, file: str) -> set[str]:
            return super().tests_touching_file(file) if file == paths[0] else set()

    selector = CoverageSelector(
        PartialDB(), tmp_path, allow_import_sanity=True, no_data_policy="ignore"
    )
    result = selector.decide(paths, dict.fromkeys(paths, _diff(_KERNEL, after)))
    assert not result.ok
    assert paths[1] in result.reason


def test_expanded_import_rejects_helper_cycle_without_tests(tmp_path: Path) -> None:
    path = "tensorrt_llm/kernel.py"
    after = _KERNEL.replace("return 1", "return 2") + _PREFIX
    (tmp_path / path).parent.mkdir()
    (tmp_path / path).write_text(after)
    helpers = tmp_path / "tests/unittest"
    helpers.mkdir(parents=True)
    (helpers / "left.py").write_text("from tensorrt_llm.kernel import Tile\nimport right\n")
    (helpers / "right.py").write_text("import left\n")
    result = CoverageSelector(_DB(), tmp_path, allow_import_sanity=True).decide(
        [path], {path: _diff(_KERNEL, after)}
    )
    assert not result.ok
    assert "unbounded test reference" in result.reason
