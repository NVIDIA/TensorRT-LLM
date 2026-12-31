#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for CoverageSelector: changed Python files -> per-stage impacted/skippable sets."""

from __future__ import annotations

import difflib
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from ._dataclass_helpers import ADDED_DATACLASS, added_dataclass_change

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
import cbts.coverage.selection.selector as coverage_selector
from cbts.blocks import Block, Stage, YAMLIndex, normalize_test_id
from cbts.command.main import (
    COVERAGE_NEEDS_DIFF_FOR,
    Selector,
    _coverage_decline_category,
    _load_pr_inputs,
    main,
)
from cbts.coverage.selection.selector import CoverageSelector
from cbts.coverage.selection.touch_db import db_key
from cbts.coverage.tier import apply_coverage_tier, coverage_preflight
from cbts.rules.base import PRInputs
from cbts.rules.docs import CPU_TEST_YAML_STEM, DOCS_STAGE, DocsRule

REPO_ROOT = Path(__file__).resolve().parents[4]

pytestmark = pytest.mark.cpu_only


class _FakeDB:
    def __init__(self) -> None:
        self.rows = {
            "helper": set(),
            "caller": {"A10-PyTorch-1/test_caller"},
        }

    def file_has_touch_rows(self, _path: str) -> bool:
        return True

    def tests_touching_func(self, _path: str, qualname: str) -> set[str]:
        return set(self.rows.get(qualname, set()))

    def tests_touching_file(self, _path: str) -> set[str]:
        return {
            "A10-PyTorch-1/test_caller",
            "A10-PyTorch-1/test_unrelated",
        }

    def known_by_family(self) -> dict[str, set[str]]:
        return {"A10-PyTorch": {"test_caller", "test_unrelated"}}

    def untrusted_tests(self, *_args) -> set[str]:
        return set()

    def model_classes_by_family(self, *_args) -> dict[tuple[str, str], frozenset[tuple[str, str]]]:
        return {}


@pytest.mark.parametrize("kind", ["runtime", "uncovered_function", "test_consumer", "test_file"])
def test_dedup_evidence_requires_direct_production_function_rows(tmp_path: Path, kind: str) -> None:
    path = (
        "tests/test_common/helper.py"
        if kind in ("test_file", "test_consumer")
        else "tensorrt_llm/helper.py"
    )
    old = "def caller():\n    return 1\n"
    new = "def caller():\n    return 2\n"
    if kind == "uncovered_function":
        old, new = "def helper():\n    return 1\n", "def helper():\n    return 2\n"
    elif kind == "test_consumer":
        old = "VALUE = 1\ndef caller():\n    return VALUE\n"
        new = old.replace("VALUE = 1", "VALUE = 2")
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    source.write_text(new)
    diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True)))
    selection = CoverageSelector(_FakeDB(), tmp_path)
    result = selection.decide([path], {path: diff})
    assert result.ok, result.reason
    if kind == "uncovered_function":
        assert result.dependency_impacted == {"A10-PyTorch": {"test_caller", "test_unrelated"}}
    elif kind in ("test_file", "test_consumer"):
        assert not result.consumer_function_tests
        assert result.dependency_impacted == {"A10-PyTorch": {"test_caller"}}
    projection = result.changed_function_tests
    assert projection == (
        {(path, "caller"): {"A10-PyTorch-1/test_caller"}} if kind == "runtime" else {}
    )


@pytest.mark.parametrize(
    "suffix",
    [
        " ISOLATION",
        " ISOLATION TIMEOUT (90)",
        " TIMEOUT (90) ISOLATION",
        " ISOLATION SKIP (bug)",
        " ISOLATION # run separately",
    ],
)
@pytest.mark.parametrize(
    "entry",
    [
        "unittest/llmapi/test_mpi_session.py",
        "test_e2e.py::test_openai_chat_multimodal_example",
        'unittest/llmapi/test_mpi_lifecycle.py -k "all_failure-2 or reuse-2"',
    ],
)
def test_isolation_directives_do_not_change_coverage_identity(entry: str, suffix: str) -> None:
    assert normalize_test_id(entry + suffix) == entry
    assert db_key(entry + suffix) == db_key(entry)


def test_isolation_in_a_quoted_keyword_expression_is_preserved() -> None:
    entry = 'unittest/llmapi/test_mpi_session.py -k "normal or ISOLATION"'
    assert normalize_test_id(entry) == entry
    assert normalize_test_id(entry + " ISOLATION") == entry


@pytest.mark.parametrize("unittest", [False, True])
def test_isolation_entries_keep_impact_and_capture_checks(tmp_path: Path, unittest: bool) -> None:
    """Only a trusted, unaffected isolation entry is pruned; execution directives stay intact."""
    path = "tensorrt_llm/example.py"
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    source.write_text("def caller():\n    return 2\n")
    pr = PRInputs(
        changed_files=[path],
        diffs={path: "@@ -1,2 +1,2 @@\n def caller():\n-    return 1\n+    return 2\n"},
    )
    prefix = "unittest/llmapi/test_" if unittest else "test_e2e.py::test_"
    names = [prefix + name + (".py" if unittest else "") for name in ("caller", "safe", "unsafe")]
    keys = [f"test_unittests.py::test_unittests_v2[{name}]" if unittest else name for name in names]
    entries = [name + " ISOLATION" for name in names]
    stage = "A10-PyTorch-1"

    class IsolationDB(_FakeDB):
        def tests_touching_func(self, _path: str, qualname: str) -> set[str]:
            return {f"{stage}/{keys[0]}"} if qualname == "caller" else set()

        def tests_touching_file(self, _path: str) -> set[str]:
            return {f"{stage}/{key}" for key in keys}

        def known_by_family(self) -> dict[str, set[str]]:
            return {"A10-PyTorch": set(keys)}

        def untrusted_tests(self, *_args) -> set[str]:
            return {f"{stage}/{keys[2]}"}

    index = YAMLIndex()
    index.blocks = [Block("l0_a10", 0, {}, entries.copy())]
    stages = {stage: Stage(stage, "l0_a10", "x86_64", 1, 1)}
    result, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, IsolationDB())

    assert result is not None, note
    assert result.removed == {("l0_a10", 0): {entries[1]}}
    assert not result.dropped
    assert index.blocks[0].tests == entries


@pytest.mark.parametrize(
    "path",
    [
        "conftest.py",
        "tests/integration/defs/conftest.py",
        "tests/test_common/llm_data.py",
        "tests/unittest/conftest.py",
        "examples/helper.py",
        "scripts/helper.py",
        "examples/tensorrt_llm/helper.py",
    ],
)
def test_coverage_tier_uses_attributed_coverage_in_selection_scope(
    tmp_path: Path, path: str
) -> None:
    """A covered helper keeps its callers and allows unrelated test entries to be pruned."""
    source = tmp_path / path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("def caller():\n    return 2\n")
    pr = PRInputs(
        changed_files=[path],
        diffs={path: "@@ -1,2 +1,2 @@\n def caller():\n-    return 1\n+    return 2\n"},
    )

    class PathDB(_FakeDB):
        def file_has_touch_rows(self, file: str) -> bool:
            return file == path

        def tests_touching_func(self, file: str, qualname: str) -> set[str]:
            assert file == path
            return super().tests_touching_func(file, qualname)

    index = YAMLIndex()
    index.blocks = [Block("l0_a10", 0, {}, ["test_caller", "test_unrelated"])]
    stages = {
        "A10-PyTorch-1": Stage(
            name="A10-PyTorch-1",
            yaml_stem="l0_a10",
            cpu_arch="x86_64",
            split_id=1,
            total_splits=1,
        )
    }

    assert coverage_preflight(pr, [], set()) == ([path], "")
    result, note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, PathDB())

    assert result is not None, note
    assert result.removed == {("l0_a10", 0): {"test_unrelated"}}
    assert not result.dropped


@pytest.mark.parametrize(
    "path",
    [
        "conftest.py",
        "tests/integration/defs/conftest.py",
        "tests/unittest/conftest.py",
        "tests/test_common/session_reuse.py",
        "tests/test_common/plugins/shared.py",
    ],
)
def test_shared_session_fixture_requires_sanity_with_first_consumer_rows(
    tmp_path: Path, path: str
) -> None:
    """Only the CI tier can schedule sanity for consumers missing from coverage."""
    source = tmp_path / path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        'import pytest\n@pytest.fixture(scope="session")\ndef shared():\n    return 2\n'
    )
    diff = (
        '@@ -1,4 +1,4 @@\n import pytest\n @pytest.fixture(scope="session")\n'
        " def shared():\n-    return 1\n+    return 2\n"
    )

    class SharedFixtureDB(_FakeDB):
        def __init__(self) -> None:
            self.rows = {"shared": {"A10-PyTorch-1/test_first"}}

        def known_by_family(self) -> dict[str, set[str]]:
            return {"A10-PyTorch": {"test_first", "test_second"}}

    pr = PRInputs(changed_files=[path], diffs={path: diff})
    residual, note = coverage_preflight(pr, [], set())
    result = CoverageSelector(SharedFixtureDB(), tmp_path).decide(residual, pr.diffs)

    assert not note
    assert not result.ok
    assert "shared test infrastructure" in result.reason
    assert not result.skippable
    assert _coverage_decline_category(result.reason) == "shared_test_infrastructure"
    # The fixture ran for test_first. YAML order does not identify that consumer.
    index = YAMLIndex()
    index.blocks = [Block("l0_a10", 0, {}, ["test_second", "test_first"])]
    stages = {"A10-PyTorch-1": Stage("A10-PyTorch-1", "l0_a10", "x86", 1, 1)}
    tier, tier_note = apply_coverage_tier(pr, [], set(), stages, index, tmp_path, SharedFixtureDB())
    assert tier is not None, tier_note
    assert tier.detail["shared_state_sanity"] == {path: f"{path}::shared (shared fixture)"}
    assert tier.detail["impacted"] == 1
    assert tier.removed == {("l0_a10", 0): {"test_second"}}


@pytest.mark.parametrize(
    "source",
    [
        'import pytest\n@pytest.fixture(scope="session")\ndef shared():\n    return 2\n',
        'from pytest import fixture\n@fixture(scope="module")\ndef shared():\n    return 2\n',
        "def pytest_collection_modifyitems(items):\n    return 2\n",
    ],
)
def test_selector_declines_pytest_modules_outside_tests(tmp_path: Path, source: str) -> None:
    """Plugin eligibility depends on its pytest role as well as its path."""
    path = "scripts/shared.py"
    selector = CoverageSelector(_FakeDB(), tmp_path, read_source=lambda _path: source)

    before = source.replace("return 2", "return 1")
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    result = selector.decide([path], {path: diff})

    assert not result.ok
    assert "shared test infrastructure" in result.reason
    assert not result.skippable


def test_selector_does_not_borrow_core_coverage_for_nested_package_path(tmp_path: Path) -> None:
    """A same-named module in examples has its own DB identity."""
    path = "examples/tensorrt_llm/helper.py"

    class CoreOnlyDB(_FakeDB):
        def file_has_touch_rows(self, file: str) -> bool:
            return file == "tensorrt_llm/helper.py"

    core = "tensorrt_llm/helper.py"
    source = "def caller():\n    return 2\n"
    diff = "@@ -1,2 +1,2 @@\n def caller():\n-    return 1\n+    return 2\n"
    selector = CoverageSelector(CoreOnlyDB(), tmp_path, read_source=lambda _: source)
    result = selector.decide([path], {path: diff})
    assert result.ok, result.reason
    assert result.zero_touch_files == {path}
    assert not result.impacted
    assert not result.no_data_funcs
    assert result.skippable == CoreOnlyDB().known_by_family()

    mixed = selector.decide([core, path], {core: diff, path: diff})
    assert mixed.ok, mixed.reason
    assert mixed.impacted == {"A10-PyTorch": {"test_caller"}}
    assert mixed.skippable == {"A10-PyTorch": {"test_unrelated"}}
    assert not selector.decide([core], {core: diff}).zero_touch_files

    missing = selector.decide([path], {})
    assert not missing.ok
    assert missing.no_diff_files == [path]


def test_zero_touch_outside_collection_declines_even_with_sanity_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(coverage_selector, "_collection_patterns", lambda: ("tensorrt_llm/*.py",))
    path = "tests/test_common/common.py"
    source = "def similarity_score(a, b):\n    return 0\n"
    diff = "@@ -1,2 +1,2 @@\n def similarity_score(a, b):\n-    return 1\n+    return 0\n"

    class ExcludedDB(_FakeDB):
        def file_has_touch_rows(self, file: str) -> bool:
            return False

    selector = CoverageSelector(
        ExcludedDB(), tmp_path, read_source=lambda _: source, import_sanity_files={path}
    )
    result = selector.decide([path], {path: diff})
    assert not result.ok
    assert path in result.reason
    assert _coverage_decline_category(result.reason) == "outside_collection"
    assert not result.skippable


@pytest.mark.parametrize("path", ["tests/helper.cu", "examples/config.json", "setup.cfg"])
def test_coverage_tier_declines_non_python_even_with_db_rows(tmp_path: Path, path: str) -> None:
    """DB presence cannot make the Python AST selector analyze another language."""
    pr = PRInputs(changed_files=[path], diffs={})

    residual, note = coverage_preflight(pr, [], set())
    result = CoverageSelector(_FakeDB(), tmp_path).decide(residual, {})

    assert path in note
    assert not result.ok
    assert result.reason == f"non-Python residual file: {path}"
    assert _coverage_decline_category(note) == "non_python"


def test_coverage_cli_requests_diffs_for_python_in_every_directory() -> None:
    """Jenkins must fetch the diff before a newly eligible path reaches Tier 2."""
    result = CliRunner().invoke(main, ["--list-needed-diffs"])

    assert result.exit_code == 0, result.output
    assert COVERAGE_NEEDS_DIFF_FOR == ("**/*.py",)
    assert set(COVERAGE_NEEDS_DIFF_FOR) <= set(result.output.splitlines())


@pytest.mark.parametrize(
    ("before", "source", "reason"),
    (
        (
            "import sys\nC = sys.modules[__name__]\nVALUE = 1\n"
            "def helper():\n    return VALUE\n"
            "class Kernel:\n    def kern(self):\n        return C.VALUE\n",
            "import sys\nC = sys.modules[__name__]\nVALUE = 2\n"
            "def helper():\n    return VALUE\n"
            "class Kernel:\n    def kern(self):\n        return C.VALUE\n",
            "unresolved module attribute consumer",
        ),
        (
            '@fast_custom_op("trtllm::helper")\ndef helper(value: int):\n    return value\n',
            '@fast_custom_op("trtllm::helper")\n'
            "def helper(value: int, option: int = 0):\n    return value\n",
            "class/signature import change",
        ),
    ),
)
def test_selector_declines_unbounded_alias_and_decorator_effects_with_consumer_rows(
    before: str, source: str, reason: str
) -> None:
    path = "tensorrt_llm/example.py"
    db = _FakeDB()
    db.rows["helper"] = {"A10-PyTorch-1/test_caller"}
    selector = CoverageSelector(
        db,
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, _names: set(),
    )
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))

    result = selector.decide([path], {path: diff})

    assert not result.ok
    assert reason in result.reason
    assert not result.skippable


class _ImportReplacementDB(_FakeDB):
    def __init__(self) -> None:
        self.rows_by_symbol = {
            ("tensorrt_llm/pkg/helpers.py", "old_helper"): {"A10-PyTorch-1/test_old"},
            ("tensorrt_llm/pkg/helpers.py", "new_helper"): {"A10-PyTorch-1/test_new"},
            ("tensorrt_llm/pkg/consumer.py", "consumer"): {"A10-PyTorch-1/test_consumer"},
        }

    def tests_touching_func(self, path: str, qualname: str) -> set[str]:
        return set(self.rows_by_symbol.get((path, qualname), set()))

    def tests_touching_file(self, path: str) -> set[str]:
        return {
            test
            for (row_path, _), tests in self.rows_by_symbol.items()
            if row_path == path
            for test in tests
        }

    def known_by_family(self) -> dict[str, set[str]]:
        return {
            "A10-PyTorch": {
                "test_old",
                "test_new",
                "test_consumer",
                "test_unrelated",
            }
        }


class _ExternalTestReferenceDB(_FakeDB):
    def known_by_family(self) -> dict[str, set[str]]:
        return {
            "CPU-Generic-x86": {
                "test_unittests.py::test_unittests_v2[unittest/pkg]",
                "test_unittests.py::test_unittests_v2[unittest/pkg/test_unrelated.py]",
            },
            "B300-PyTorch": {
                "test_unittests.py::test_unittests_v2[unittest/pkg/test_consumer.py::test_one]",
                "test_unittests.py::test_unittests_v2[unittest/pkg/test_consumer.py::test_two]",
                "test_unittests.py::test_unittests_v2[unittest/pkg/test_unrelated.py::test_one]",
            },
        }


def test_coverage_tier_uses_raw_diff_for_comment_only_core_change(tmp_path: Path) -> None:
    path = "tensorrt_llm/example.py"
    source_path = tmp_path / path
    source_path.parent.mkdir(parents=True)
    source_path.write_text("# updated explanation\nVALUE = 521\n")
    raw_diff = "@@ -1,2 +1,2 @@\n-# old explanation\n+# updated explanation\n VALUE = 521\n"
    yaml_index = YAMLIndex()
    yaml_index.blocks = [
        Block(
            yaml_stem="l0_a10",
            block_index=0,
            condition={},
            tests=["test_caller", "test_unrelated"],
        )
    ]
    stages = {
        "A10-PyTorch-1": Stage(
            name="A10-PyTorch-1",
            yaml_stem="l0_a10",
            cpu_arch="x86_64",
            split_id=1,
            total_splits=1,
        )
    }
    pr = PRInputs(changed_files=[path], diffs={path: ""}, raw_diffs={path: raw_diff})

    result, note = apply_coverage_tier(pr, [], set(), stages, yaml_index, tmp_path, _FakeDB())

    assert result is not None, note
    assert result.removed == {("l0_a10", 0): {"test_caller", "test_unrelated"}}
    assert result.dropped == {"A10-PyTorch-1"}


@pytest.mark.parametrize("import_sanity", [False, True])
def test_selector_uses_local_caller_rows_for_no_data_import_consumer(import_sanity: bool) -> None:
    path = "tensorrt_llm/example.py"
    source = (
        "VALUE = 521\n\ndef helper():\n    return VALUE\n\ndef caller():\n    return helper()\n"
    )
    diff = "@@ -0,0 +1 @@\n+VALUE = 521\n"
    selector = CoverageSelector(
        _FakeDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, _names: set(),
        import_sanity_files={path} if import_sanity else set(),
    )

    result = selector.decide([path], {path: diff})

    assert result.ok
    assert not result.import_sanity_files
    assert result.impacted == {"A10-PyTorch": {"test_caller"}}
    assert result.skippable == {"A10-PyTorch": {"test_unrelated"}}
    assert result.no_data_funcs == ["tensorrt_llm/example.py::helper"]
    assert result.caller_bounded_funcs == ["tensorrt_llm/example.py::helper"]
    assert not result.consumer_function_tests
    assert result.dependency_impacted == result.impacted


def test_class_consumer_protects_only_declaration_hits_after_shard_union(tmp_path: Path) -> None:
    path = "tensorrt_llm/example.py"
    old = "class Example:\n    def run(self):\n        return 1\n"
    new = "class Example:\n    _last = 0\n    def run(self):\n        return self._last\n"
    diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True)))
    db = _FakeDB()
    db.rows["Example"] = {
        "A10-PyTorch-1/test_unrelated",
        "A10-PyTorch-1/test_caller",
        "H100-PyTorch-1/test_caller",
    }
    db.rows["Example.run"] = {"A10-PyTorch-2/test_caller"}
    selector = CoverageSelector(db, tmp_path, read_source=lambda _path: new)
    result = selector.decide([path], {path: diff})
    assert result.ok, result.reason
    assert (
        result.consumer_function_tests
        == result.changed_function_tests
        == {(path, "Example.run"): db.rows["Example.run"]}
    )
    assert result.declaration_function_tests == {(path, "Example"): db.rows["Example"]}
    assert result.dependency_impacted == {
        "A10-PyTorch": {"test_unrelated"},
        "H100-PyTorch": {"test_caller"},
    }


def test_selector_resolves_closure_change_to_its_own_recorded_qualname() -> None:
    """A changed line in a decorator's wrapper resolves precisely, not file-wide.

    The wrapper has its own DB rows, like any other function, and the selector
    resolves them directly rather than bounding the change to the whole file.
    """
    path = "tensorrt_llm/example.py"
    before = (
        "def decorator(func):\n"
        "    def wrapper(*args, **kwargs):\n"
        "        return func(*args, **kwargs)\n"
        "    return wrapper\n"
    )
    source = (
        "def decorator(func):\n"
        "    def wrapper(*args, **kwargs):\n"
        "        return func(*args, **kwargs) + 1\n"
        "    return wrapper\n"
    )
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    db = _FakeDB()
    db.rows["decorator.<locals>.wrapper"] = {"A10-PyTorch-1/test_caller"}
    selector = CoverageSelector(
        db,
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide([path], {path: diff})

    assert result.ok, result.reason
    assert result.impacted == {"A10-PyTorch": {"test_caller"}}
    assert result.skippable == {"A10-PyTorch": {"test_unrelated"}}
    assert result.no_data_funcs == []


def test_selector_falls_back_to_file_level_for_closure_with_no_db_rows() -> None:
    """A closure change with no recorded rows yet uses the ordinary no-data policy.

    Same file-level fallback any other never-recorded function gets.
    """
    path = "tensorrt_llm/example.py"
    before = (
        "def decorator(func):\n"
        "    def wrapper(*args, **kwargs):\n"
        "        return func(*args, **kwargs)\n"
        "    return wrapper\n"
    )
    source = (
        "def decorator(func):\n"
        "    def wrapper(*args, **kwargs):\n"
        "        return func(*args, **kwargs) + 1\n"
        "    return wrapper\n"
    )
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    selector = CoverageSelector(
        _FakeDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide([path], {path: diff})

    assert result.ok, result.reason
    assert result.impacted == {"A10-PyTorch": {"test_caller", "test_unrelated"}}
    assert result.skippable == {"A10-PyTorch": set()}
    assert result.no_data_funcs == ["tensorrt_llm/example.py::decorator.<locals>.wrapper"]
    assert result.caller_bounded_funcs == []


class _ClosureConsumerDB:
    """A DB where a closure's own body, not its enclosing def, touches a test."""

    def __init__(self) -> None:
        self.rows = {
            "outer": {"A10-PyTorch-1/test_constructs_only"},
            "outer.<locals>.inner": {"A10-PyTorch-1/test_invokes_cached_closure"},
        }

    def file_has_touch_rows(self, _path: str) -> bool:
        return True

    def tests_touching_func(self, _path: str, qualname: str) -> set[str]:
        return set(self.rows.get(qualname, set()))

    def tests_touching_file(self, _path: str) -> set[str]:
        return {
            "A10-PyTorch-1/test_constructs_only",
            "A10-PyTorch-1/test_invokes_cached_closure",
            "A10-PyTorch-1/test_unrelated",
        }

    def known_by_family(self) -> dict[str, set[str]]:
        return {
            "A10-PyTorch": {
                "test_constructs_only",
                "test_invokes_cached_closure",
                "test_unrelated",
            }
        }

    def untrusted_tests(self, *_args) -> set[str]:
        return set()


def test_selector_resolves_changed_literal_to_its_closures_own_consumer() -> None:
    """A changed top-level literal a closure's body reads resolves to the closure.

    The test that constructs the closure (calling the outer def) and the test
    that later invokes it can differ -- a cached decorator or a session-scoped
    fixture built this way, say. Resolving the consumer to the outer def would
    find only the constructing test; resolving it to the closure that actually
    reads the binding finds the test that actually depends on it.
    """
    path = "tensorrt_llm/example.py"
    before = (
        "_VALUE = 521\n\ndef outer():\n    def inner():\n        return _VALUE\n    return inner\n"
    )
    source = (
        "_VALUE = 522\n\ndef outer():\n    def inner():\n        return _VALUE\n    return inner\n"
    )
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    selector = CoverageSelector(
        _ClosureConsumerDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide([path], {path: diff})

    assert result.ok, result.reason
    assert result.impacted == {"A10-PyTorch": {"test_invokes_cached_closure"}}
    assert result.skippable == {"A10-PyTorch": {"test_constructs_only", "test_unrelated"}}


@pytest.mark.parametrize("covered_caller", (True, False))
def test_selector_bounds_new_dataclass_methods_by_existing_binding_consumers(
    covered_caller: bool,
) -> None:
    source, diff = added_dataclass_change(ADDED_DATACLASS)
    checked_bindings: set[str] = set()

    def external(_path: str, names: set[str]) -> set[str]:
        checked_bindings.update(names)
        return set()

    db = _FakeDB()
    if not covered_caller:
        db.rows["caller"] = set()
    selector = CoverageSelector(
        db, REPO_ROOT, read_source=lambda _path: source, external_references=external
    )

    result = selector.decide(["tensorrt_llm/example.py"], {"tensorrt_llm/example.py": diff})

    assert result.ok, result.reason
    assert "Budget" in checked_bindings
    assert result.impacted == {
        "A10-PyTorch": {"test_caller"} | (set() if covered_caller else {"test_unrelated"})
    }
    assert result.skippable == {"A10-PyTorch": {"test_unrelated"} if covered_caller else set()}
    assert result.caller_bounded_funcs == (
        ["tensorrt_llm/example.py::helper"] if covered_caller else []
    )


def test_selector_preserves_external_references_to_new_dataclasses() -> None:
    source, diff = added_dataclass_change(ADDED_DATACLASS)
    selector = CoverageSelector(
        _FakeDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, names: names & {"Budget"},
    )

    result = selector.decide(["tensorrt_llm/example.py"], {"tensorrt_llm/example.py": diff})

    assert not result.ok
    assert "external binding" in result.reason


@pytest.mark.parametrize(
    ("imports", "expression"),
    (
        ("", "dir(module)"),
        ("", "getattr(__import__(__name__), name)"),
        ("import importlib\n", "getattr(importlib.import_module(__name__), name)"),
        (
            "from importlib import import_module as load\n",
            "getattr(load(__name__), name)",
        ),
    ),
)
def test_selector_declines_reflective_new_dataclass_consumers(
    imports: str, expression: str
) -> None:
    prefix = "from dataclasses import dataclass\n" + imports + "\n"
    discover = f"def discover(module, name):\n    return {expression}\n"
    before = prefix + discover
    source = prefix + ADDED_DATACLASS + "\n" + discover
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    db = _FakeDB()
    db.rows["discover"] = {"A10-PyTorch-1/test_caller"}
    selector = CoverageSelector(
        db,
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide(["tensorrt_llm/example.py"], {"tensorrt_llm/example.py": diff})

    assert not result.ok
    assert "class/signature import change" in result.reason
    assert not result.skippable


@pytest.mark.parametrize(
    "reference_path",
    (
        None,
        "tests/unittest/pkg/test_consumer.py",
        "tensorrt_llm/consumer.py",
        "tests/unittest/missing/test_missing.py",
    ),
)
def test_selector_checks_new_dataclass_external_references_without_local_consumers(
    reference_path: str | None,
) -> None:
    prefix = "from dataclasses import dataclass\n\n"
    source = prefix + ADDED_DATACLASS
    diff = "".join(difflib.unified_diff(prefix.splitlines(True), source.splitlines(True)))
    checked_bindings: set[str] = set()

    def external(_path: str, names: set[str]) -> dict[str, set[str]]:
        checked_bindings.update(names)
        return {"Budget": {reference_path}} if reference_path and "Budget" in names else {}

    db = _ExternalTestReferenceDB()
    selector = CoverageSelector(
        db, REPO_ROOT, read_source=lambda _path: source, external_reference_paths=external
    )

    result = selector.decide(["tensorrt_llm/example.py"], {"tensorrt_llm/example.py": diff})

    assert checked_bindings == {"Budget"}
    if reference_path is None:
        assert result.ok
        assert not result.impacted
        assert result.skippable == db.known_by_family()
    elif reference_path == "tests/unittest/pkg/test_consumer.py":
        assert result.ok
        assert result.impacted == {
            "CPU-Generic-x86": {"test_unittests.py::test_unittests_v2[unittest/pkg]"},
            "B300-PyTorch": {
                "test_unittests.py::test_unittests_v2[unittest/pkg/test_consumer.py::test_one]",
                "test_unittests.py::test_unittests_v2[unittest/pkg/test_consumer.py::test_two]",
            },
        }
        assert result.skippable == {
            family: tests - result.impacted[family]
            for family, tests in db.known_by_family().items()
        }
    else:
        assert not result.ok
        assert "external binding" in result.reason
        assert reference_path in result.reason
        assert not result.skippable


@pytest.mark.parametrize("reference_api", ("names", "paths"))
def test_selector_rejects_external_transitive_no_data_caller(reference_api: str) -> None:
    path = "tensorrt_llm/example.py"
    source = (
        "VALUE = 522\n\ndef helper():\n    return VALUE\n\n"
        "def external():\n    return helper()\n\n"
        "def caller():\n    return helper(), external()\n"
    )
    options = (
        {"external_references": lambda _path, names: names & {"external"}}
        if reference_api == "names"
        else {
            "external_reference_paths": lambda _path, names: {
                name: {"tensorrt_llm/consumer.py"} for name in names & {"external"}
            }
        }
    )
    selector = CoverageSelector(_FakeDB(), REPO_ROOT, read_source=lambda _path: source, **options)

    result = selector.decide([path], {path: "@@ -1 +1 @@\n-VALUE = 521\n+VALUE = 522\n"})

    assert not result.ok
    assert "external" in result.reason


def test_selector_uses_transitive_local_caller_rows_when_no_external_reference() -> None:
    path = "tensorrt_llm/example.py"
    source = (
        "VALUE = 522\n\ndef helper():\n    return VALUE\n\n"
        "def middle():\n    return helper()\n\n"
        "def caller():\n    return middle()\n"
    )
    selector = CoverageSelector(
        _FakeDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide([path], {path: "@@ -1 +1 @@\n-VALUE = 521\n+VALUE = 522\n"})

    assert result.ok
    assert result.impacted == {"A10-PyTorch": {"test_caller"}}
    assert result.skippable == {"A10-PyTorch": {"test_unrelated"}}
    assert result.caller_bounded_funcs == ["tensorrt_llm/example.py::helper"]


@pytest.mark.parametrize("class_scope", (False, True))
@pytest.mark.parametrize("has_import_rows", (False, True))
def test_selector_docstring_replacement_preserves_import_rows_or_file_bound(
    class_scope: bool, has_import_rows: bool
) -> None:
    path = "tensorrt_llm/example.py"
    scope = "Example" if class_scope else "<module>"
    indent = "    " if class_scope else ""
    prefix = "class Example:\n" if class_scope else ""
    source = f'{prefix}{indent}"new docs"\n'
    diff = (
        f"@@ -1,{2 if class_scope else 1} +1,{2 if class_scope else 1} @@\n"
        + (" class Example:\n" if class_scope else "")
        + f'-{indent}"old docs"\n+{indent}"new docs"\n'
    )
    db = _FakeDB()
    if has_import_rows:
        db.rows[scope] = {"A10-PyTorch-1/test_caller"}
    selector = CoverageSelector(
        db,
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide([path], {path: diff})

    assert result.ok
    expected = {"test_caller"} if has_import_rows else {"test_caller", "test_unrelated"}
    assert result.impacted == {"A10-PyTorch": expected}


def test_selector_docstring_replacement_keeps_external_binding_check() -> None:
    path = "tensorrt_llm/example.py"
    selector = CoverageSelector(
        _FakeDB(),
        REPO_ROOT,
        read_source=lambda _path: '"new docs"\n',
        external_references=lambda _path, names: names & {"__doc__"},
    )

    result = selector.decide([path], {path: '@@ -1 +1 @@\n-"old docs"\n+"new docs"\n'})

    assert not result.ok
    assert "__doc__" in result.reason


def _write_import_replacement_files(
    tmp_path: Path,
    *,
    include_old_binding: bool = True,
    include_new_helper: bool = True,
) -> tuple[str, str]:
    package = tmp_path / "tensorrt_llm/pkg"
    package.mkdir(parents=True)
    old_binding = "old_helper = object()\n" if include_old_binding else ""
    new_helper = "\ndef new_helper():\n    return 2\n" if include_new_helper else ""
    (package / "helpers.py").write_text(f"{old_binding}{new_helper}")
    (package / "consumer.py").write_text(
        "from .helpers import new_helper\n\ndef consumer():\n    return new_helper()\n"
    )
    path = "tensorrt_llm/pkg/consumer.py"
    diff = (
        "@@ -1,4 +1,4 @@\n"
        "-from .helpers import old_helper\n"
        "+from .helpers import new_helper\n"
        " \n"
        " def consumer():\n"
        "-    return old_helper()\n"
        "+    return new_helper()\n"
    )
    return path, diff


@pytest.mark.parametrize("import_sanity", [False, True])
def test_selector_ignores_old_binding_rows_and_uses_new_function_and_consumer_rows(
    tmp_path: Path,
    import_sanity: bool,
) -> None:
    path, diff = _write_import_replacement_files(tmp_path)
    checked_bindings: list[set[str]] = []

    def external_references(_path: str, names: set[str]) -> set[str]:
        checked_bindings.append(names)
        return names & {"new_helper"}

    selector = CoverageSelector(
        _ImportReplacementDB(),
        tmp_path,
        external_references=external_references,
        import_sanity_files={path} if import_sanity else set(),
    )

    result = selector.decide([path], {path: diff})

    assert result.ok
    assert not result.import_sanity_files
    assert result.impacted == {"A10-PyTorch": {"test_new", "test_consumer"}}
    assert result.dependency_impacted == {"A10-PyTorch": {"test_new"}}
    assert result.consumer_function_tests == {(path, "consumer"): {"A10-PyTorch-1/test_consumer"}}
    assert result.skippable == {"A10-PyTorch": {"test_old", "test_unrelated"}}
    assert checked_bindings == [{"old_helper"}]


def test_uncovered_consumer_keeps_import_target_coverage(tmp_path: Path) -> None:
    path, diff = _write_import_replacement_files(tmp_path)

    class TargetOnlyDB(_ImportReplacementDB):
        def file_has_touch_rows(self, file: str) -> bool:
            return file != path

    result = CoverageSelector(
        TargetOnlyDB(),
        tmp_path,
        external_references=lambda _path, _names: set(),
        import_sanity_files={path},
    ).decide([path], {path: diff})
    assert result.ok, result.reason
    assert result.import_sanity_files == {path}
    assert result.zero_touch_files == {path}
    assert result.impacted == {"A10-PyTorch": {"test_new"}}


@pytest.mark.parametrize("split_import", [False, True])
def test_unresolved_import_preserves_target_and_runtime_consumer(
    tmp_path: Path, split_import: bool
) -> None:
    path, diff = _write_import_replacement_files(tmp_path)
    if split_import:
        before = (
            "from external import old_helper, stable\n\ndef consumer():\n    return old_helper()\n"
        )
        after = "from external import stable\n" + (tmp_path / path).read_text()
        (tmp_path / path).write_text(after)
        diff = "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True)))
    selector = CoverageSelector(
        _ImportReplacementDB(),
        tmp_path,
        external_references=lambda _path, names: names & {"old_helper"},
        import_sanity_files={path},
    )
    result = selector.decide([path], {path: diff})
    assert result.ok, result.reason
    assert result.import_sanity_files == {path}
    assert result.impacted == {"A10-PyTorch": {"test_new", "test_consumer"}}
    assert result.skippable == {"A10-PyTorch": {"test_old", "test_unrelated"}}


def test_selector_keeps_external_check_for_rebound_import_binding(tmp_path: Path) -> None:
    path, diff = _write_import_replacement_files(tmp_path)
    selector = CoverageSelector(
        _ImportReplacementDB(),
        tmp_path,
        external_references=lambda _path, names: names & {"old_helper"},
    )

    result = selector.decide([path], {path: diff})

    assert not result.ok
    assert "external binding reference(s)" in result.reason
    assert "old_helper" in result.reason


def test_selector_declines_missing_old_static_binding(tmp_path: Path) -> None:
    path, diff = _write_import_replacement_files(tmp_path, include_old_binding=False)
    selector = CoverageSelector(
        _ImportReplacementDB(),
        tmp_path,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide([path], {path: diff})

    assert not result.ok
    assert "old import target is not a static binding" in result.reason


def test_selector_declines_missing_imported_function(tmp_path: Path) -> None:
    path, diff = _write_import_replacement_files(tmp_path, include_new_helper=False)
    selector = CoverageSelector(
        _ImportReplacementDB(),
        tmp_path,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide([path], {path: diff})

    assert not result.ok
    assert "import target is not a static function" in result.reason


def test_selector_allows_new_imported_function_without_coverage(tmp_path: Path) -> None:
    path, diff = _write_import_replacement_files(tmp_path)
    db = _ImportReplacementDB()
    db.rows_by_symbol[("tensorrt_llm/pkg/helpers.py", "new_helper")] = set()
    selector = CoverageSelector(
        db,
        tmp_path,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide([path], {path: diff})

    assert result.ok
    assert result.impacted == {"A10-PyTorch": {"test_consumer"}}
    assert result.skippable == {"A10-PyTorch": {"test_old", "test_new", "test_unrelated"}}


def test_selector_declines_when_changed_binding_has_external_reference() -> None:
    path = "tensorrt_llm/example.py"
    source = "VALUE = 521\n\ndef helper():\n    return VALUE\n"
    selector = CoverageSelector(
        _FakeDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, names: names & {"VALUE"},
    )

    result = selector.decide([path], {path: "@@ -0,0 +1 @@\n+VALUE = 521\n"})

    assert not result.ok
    assert "external binding reference(s)" in result.reason


def test_selector_uses_pre_image_consumer_for_deleted_literal() -> None:
    path = "tensorrt_llm/example.py"
    source = "\ndef helper():\n    return VALUE\n\ndef caller():\n    return helper()\n"
    diff = "@@ -1,4 +1,3 @@\n-VALUE = 521\n \n def helper():\n     return VALUE\n"
    selector = CoverageSelector(
        _FakeDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide([path], {path: diff})

    assert result.ok
    assert result.impacted == {"A10-PyTorch": {"test_caller"}}
    assert result.skippable == {"A10-PyTorch": {"test_unrelated"}}
    assert result.no_data_funcs == ["tensorrt_llm/example.py::helper"]
    assert result.caller_bounded_funcs == ["tensorrt_llm/example.py::helper"]


def test_selector_declines_deleted_literal_with_external_reference() -> None:
    path = "tensorrt_llm/example.py"
    source = "\ndef helper():\n    return VALUE\n"
    diff = "@@ -1,4 +1,3 @@\n-VALUE = 521\n \n def helper():\n     return VALUE\n"
    selector = CoverageSelector(
        _FakeDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, names: names & {"VALUE"},
    )

    result = selector.decide([path], {path: diff})

    assert not result.ok
    assert "external binding reference(s)" in result.reason
    assert "VALUE" in result.reason


@pytest.mark.parametrize("reference", ["VALUE", "helper"])
@pytest.mark.parametrize("import_sanity", [False, True])
def test_selector_selects_registered_external_test_reference(
    reference: str, import_sanity: bool
) -> None:
    path = "tensorrt_llm/example.py"
    source = "VALUE = 522\n"
    if reference == "helper":
        source += "def helper():\n    return VALUE\n"
    diff = "@@ -1 +1 @@\n-VALUE = 521\n+VALUE = 522\n"
    selector = CoverageSelector(
        _ExternalTestReferenceDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        no_data_policy="ignore",
        external_reference_paths=lambda _path, names: {
            name: {"tests/unittest/pkg/test_consumer.py"} for name in names if name == reference
        },
        import_sanity_files={path} if import_sanity else set(),
    )

    result = selector.decide([path], {path: diff})

    consumer = "test_unittests.py::test_unittests_v2[unittest/pkg]"
    unrelated = "test_unittests.py::test_unittests_v2[unittest/pkg/test_unrelated.py]"
    assert result.ok
    assert not result.import_sanity_files
    assert result.dependency_impacted == result.impacted
    assert result.impacted == {
        "B300-PyTorch": {
            "test_unittests.py::test_unittests_v2[unittest/pkg/test_consumer.py::test_one]",
            "test_unittests.py::test_unittests_v2[unittest/pkg/test_consumer.py::test_two]",
        },
        "CPU-Generic-x86": {consumer},
    }
    assert result.skippable == {
        "B300-PyTorch": {
            "test_unittests.py::test_unittests_v2[unittest/pkg/test_unrelated.py::test_one]"
        },
        "CPU-Generic-x86": {unrelated},
    }


@pytest.mark.parametrize(
    ("reference_path", "reason"),
    (
        ("tensorrt_llm/consumer.py", "non-test external reference"),
        (
            "tests/unittest/missing/test_missing.py",
            "unregistered external test reference",
        ),
    ),
)
def test_selector_declines_unbounded_external_reference_path(
    reference_path: str, reason: str
) -> None:
    path = "tensorrt_llm/example.py"
    source = "VALUE = 522\n"
    diff = "@@ -1 +1 @@\n-VALUE = 521\n+VALUE = 522\n"
    selector = CoverageSelector(
        _ExternalTestReferenceDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_reference_paths=lambda _path, names: {name: {reference_path} for name in names},
    )

    result = selector.decide([path], {path: diff})

    assert not result.ok
    assert reason in result.reason


@pytest.mark.parametrize(
    "entry",
    (
        "unittest/pkg -k focused",
        "unittest/pkg --ignore=unittest/pkg/test_consumer.py",
        "unittest/pkg --ignore unittest/pkg/test_consumer.py",
    ),
)
def test_unittest_entry_does_not_claim_partial_test_file(entry: str) -> None:
    assert not CoverageSelector._unittest_entry_covers(entry, "unittest/pkg/test_consumer.py")


def test_unittest_entry_matches_file_and_directory_entries() -> None:
    path = "unittest/pkg/test_consumer.py"

    assert CoverageSelector._unittest_entry_covers(path, path)
    assert CoverageSelector._unittest_entry_covers(f"{path}::test_one", path)
    assert CoverageSelector._unittest_entry_covers("unittest/pkg", path)
    assert not CoverageSelector._unittest_entry_covers("unittest/other", path)


def test_selector_ignores_external_reference_for_pure_new_function() -> None:
    path = "tensorrt_llm/example.py"
    source = "VALUE = 1\n\ndef helper():\n    return VALUE\n"
    diff = "@@ -1 +1,4 @@\n VALUE = 1\n+\n+def helper():\n+    return VALUE\n"
    checked_bindings: list[set[str]] = []

    def external_references(_path: str, names: set[str]) -> set[str]:
        checked_bindings.append(names)
        return names & {"helper"}

    selector = CoverageSelector(
        _FakeDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=external_references,
    )

    result = selector.decide([path], {path: diff})

    assert result.ok
    assert not checked_bindings


def test_selector_uses_file_fallback_when_consumer_escapes() -> None:
    path = "tensorrt_llm/example.py"
    source = (
        "VALUE = 521\n\n"
        "def helper():\n"
        "    return VALUE\n\n"
        "def caller():\n"
        "    alias = helper\n"
        "    return alias()\n"
    )
    selector = CoverageSelector(
        _FakeDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide([path], {path: "@@ -0,0 +1 @@\n+VALUE = 521\n"})

    assert result.ok
    assert result.impacted == {"A10-PyTorch": {"test_caller", "test_unrelated"}}
    assert result.caller_bounded_funcs == []


def test_ordinary_no_data_function_change_keeps_file_fallback() -> None:
    path = "tensorrt_llm/example.py"
    source = "def helper():\n    return 2\n\ndef caller():\n    return helper()\n"
    selector = CoverageSelector(
        _FakeDB(),
        REPO_ROOT,
        read_source=lambda _path: source,
        external_references=lambda _path, _names: set(),
    )

    result = selector.decide([path], {path: "@@ -2 +2 @@\n-    return 1\n+    return 2\n"})

    assert result.ok
    assert result.impacted == {"A10-PyTorch": {"test_caller", "test_unrelated"}}
    assert result.caller_bounded_funcs == []


@pytest.mark.parametrize("method_change", (False, True))
def test_class_docstring_and_code_changes_preserve_coverage_decision(
    tmp_path: Path, method_change: bool
) -> None:
    path = "tensorrt_llm/example.py"
    before = (
        'class Example:\n    "old docs"\n    VALUE = 1\n    def caller(self):\n        return 1\n'
    )
    source = (
        'class Example:\n    "new docs"\n'
        f"    VALUE = {1 if method_change else 2}\n"
        f"    def caller(self):\n        return {2 if method_change else 1}\n"
    )
    source_path = tmp_path / path
    source_path.parent.mkdir(parents=True)
    source_path.write_text(source)
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps({"changed_files": [path], "diffs": {path: diff}}))
    pr = _load_pr_inputs(input_path, tmp_path)
    yaml_index = YAMLIndex()
    yaml_index.blocks = [
        Block(
            yaml_stem=CPU_TEST_YAML_STEM,
            block_index=0,
            condition={},
            tests=["unittest/api_stability"],
        ),
        Block(
            yaml_stem="l0_a10",
            block_index=0,
            condition={},
            tests=["test_caller", "test_unrelated"],
        ),
    ]
    stages = {
        name: Stage(
            name=name,
            yaml_stem=stem,
            cpu_arch="x86_64",
            split_id=1,
            total_splits=1,
        )
        for name, stem in (
            ("CPU-Generic-x86-1", CPU_TEST_YAML_STEM),
            ("A10-PyTorch-1", "l0_a10"),
        )
    }
    selector = Selector(stages)
    result = selector.run(pr, [DocsRule(yaml_index, stages)])
    db = _FakeDB()
    db.rows["Example"] = {"A10-PyTorch-1/test_unrelated"}
    db.rows["Example.caller"] = {"A10-PyTorch-1/test_caller"}

    tier, note = apply_coverage_tier(
        pr, selector.pairs, selector.handled, stages, yaml_index, tmp_path, db
    )

    assert result.scope is None
    assert pr.docstring_files == {path}
    assert not pr.docstring_only_files
    assert not selector.handled
    if method_change:
        assert tier is not None, note
        assert tier.removed == {("l0_a10", 0): {"test_unrelated"}}
        assert tier.affected_stages == set(stages) | {DOCS_STAGE}
    else:
        assert tier is None
        assert "class/signature import change" in note


@pytest.mark.parametrize(
    ("path", "module"),
    [
        ("scripts/owner.py", "scripts.owner"),
        ("scripts/utils/owner.py", "scripts.utils.owner"),
        ("scripts/_torch/owner.py", "scripts._torch.owner"),
    ],
)
def test_selector_keeps_binding_consumer_without_touch_rows(
    tmp_path: Path, path: str, module: str
) -> None:
    """A constant imported by a test affects that test without executing owner frames."""
    owner = tmp_path / path
    owner.parent.mkdir(parents=True)
    owner.write_text("VALUE = 2\n")
    consumer = tmp_path / "tests/unittest/pkg/test_consumer.py"
    consumer.parent.mkdir(parents=True)
    consumer.write_text(f"from {module} import VALUE\n")
    selector = CoverageSelector(_ExternalTestReferenceDB(), tmp_path)

    result = selector.decide([path], {path: "@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"})

    assert result.ok, result.reason
    assert (
        "test_unittests.py::test_unittests_v2[unittest/pkg]" in result.impacted["CPU-Generic-x86"]
    )
    assert (
        "test_unittests.py::test_unittests_v2[unittest/pkg]"
        not in result.skippable["CPU-Generic-x86"]
    )


@pytest.mark.parametrize("scope", ["function", "module", "session", "class", "package", "dynamic"])
def test_conftest_fixture_body_selection_depends_on_scope(tmp_path: Path, scope: str) -> None:
    """Function fixtures have per-test rows; wider or unresolved scopes do not."""
    scope_value = "choose_scope" if scope == "dynamic" else repr(scope)
    source = f"import pytest\n@pytest.fixture(scope={scope_value})\ndef caller():\n    return 2\n"
    before = source.replace("return 2", "return 1")
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    result = CoverageSelector(_FakeDB(), tmp_path, read_source=lambda _path: source).decide(
        ["conftest.py"], {"conftest.py": diff}
    )

    assert result.ok is (scope == "function"), result.reason
    if result.ok:
        assert result.impacted == {"A10-PyTorch": {"test_caller"}}
        assert result.skippable == {"A10-PyTorch": {"test_unrelated"}}
    else:
        assert not result.skippable


@pytest.mark.parametrize("dependency", ["caller()", "bridge()"])
def test_conftest_shared_fixture_helper_change_declines(tmp_path: Path, dependency: str) -> None:
    """Follow direct and transitive dependencies from shared fixtures to helpers."""
    source = (
        "import pytest\ndef caller():\n    return 2\n"
        "def bridge():\n    return caller()\n"
        f'@pytest.fixture(scope="session")\ndef shared():\n    return {dependency}\n'
    )
    before = source.replace("return 2", "return 1")
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    result = CoverageSelector(_FakeDB(), tmp_path, read_source=lambda _path: source).decide(
        ["conftest.py"], {"conftest.py": diff}
    )

    assert not result.ok
    assert "shared fixture" in result.reason
    assert not result.skippable


def test_unrelated_shared_fixture_does_not_block_conftest_helper(tmp_path: Path) -> None:
    """A shared fixture elsewhere in the file is not a blanket exclusion."""
    source = (
        "import pytest\ndef caller():\n    return 2\n"
        '@pytest.fixture(scope="session")\ndef shared():\n    return 10\n'
    )
    before = source.replace("return 2", "return 1")
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    result = CoverageSelector(_FakeDB(), tmp_path, read_source=lambda _path: source).decide(
        ["conftest.py"], {"conftest.py": diff}
    )

    assert result.ok, result.reason
    assert result.skippable == {"A10-PyTorch": {"test_unrelated"}}


@pytest.mark.parametrize(
    "import_line, expression",
    [
        ("from test_common.helper import caller", "caller()"),
        ("from test_common.helper import caller as make", "make()"),
        ("import test_common.helper as helpers", "helpers.caller()"),
    ],
)
def test_shared_fixture_imported_helper_requires_sanity(
    tmp_path: Path, import_line: str, expression: str
) -> None:
    """Shared fixture dependency checks cross the harness's test_common import root."""
    path = "tests/test_common/helper.py"
    helper = tmp_path / path
    helper.parent.mkdir(parents=True)
    helper.write_text("def caller():\n    return 2\n")
    consumer = tmp_path / "tests/conftest.py"
    consumer.write_text(
        f'import pytest\n{import_line}\n@pytest.fixture(scope="session")\n'
        f"def shared():\n    return {expression}\n"
    )
    result = CoverageSelector(_FakeDB(), tmp_path).decide(
        [path], {path: "@@ -1,2 +1,2 @@\n def caller():\n-    return 1\n+    return 2\n"}
    )

    assert not result.ok
    assert "shared fixture" in result.reason
    assert "tests/conftest.py::shared" in result.reason
    assert not result.skippable

    selector = CoverageSelector(_FakeDB(), tmp_path, allow_shared_state_sanity=True)
    diff = "@@ -1,2 +1,2 @@\n def caller():\n-    return 1\n+    return 2\n"
    with_sanity = selector.decide([path], {path: diff})
    assert with_sanity.ok, with_sanity.reason
    assert with_sanity.shared_state_sanity == {path: "tests/conftest.py::shared (shared fixture)"}
    assert with_sanity.impacted == {"A10-PyTorch": {"test_caller"}}
    assert not selector.decide([], {}).shared_state_sanity


def test_unparsable_pytest_dependency_cannot_use_sanity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = "tests/test_common/helper.py"
    (tmp_path / "tests/test_common").mkdir(parents=True)
    (tmp_path / path).write_text("def caller():\n    return 2\n")
    (tmp_path / "tests/conftest.py").write_text("def invalid(")
    selector = CoverageSelector(
        _FakeDB(), tmp_path, import_sanity_files={path}, allow_shared_state_sanity=True
    )
    monkeypatch.setattr(
        selector._pytest_impact.references,
        "external_reference_paths",
        lambda *_: {"caller": {"tests/conftest.py"}},
    )
    diff = "@@ -1,2 +1,2 @@\n def caller():\n-    return 1\n+    return 2\n"
    result = selector.decide([path], {path: diff})
    assert not result.ok
    assert "unparsable dependency: tests/conftest.py" in result.reason


@pytest.mark.parametrize("decorator", ["cache", "lru_cache(maxsize=1)"])
def test_changed_cached_test_helper_declines(tmp_path: Path, decorator: str) -> None:
    source = f"from functools import cache, lru_cache\n@{decorator}\ndef caller():\n    return 2\n"
    before = source.replace("return 2", "return 1")
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    path = "tests/test_common/helper.py"
    result = CoverageSelector(_FakeDB(), tmp_path, read_source=lambda _path: source).decide(
        [path], {path: diff}
    )

    assert not result.ok
    assert "cached helper" in result.reason
    assert not result.skippable


@pytest.mark.parametrize("decorator", ["pytest.fixture", "fx", 'pytest.fixture(scope="function")'])
def test_default_function_fixtures_remain_eligible(tmp_path: Path, decorator: str) -> None:
    source = f"import pytest\nfrom pytest import fixture as fx\n@{decorator}\ndef caller():\n    return 2\n"
    before = source.replace("return 2", "return 1")
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    result = CoverageSelector(_FakeDB(), tmp_path, read_source=lambda _path: source).decide(
        ["conftest.py"], {"conftest.py": diff}
    )
    assert result.ok, result.reason
    assert result.skippable == {"A10-PyTorch": {"test_unrelated"}}


def test_per_test_hook_body_remains_eligible(tmp_path: Path) -> None:
    source = "def pytest_runtest_setup(item):\n    return 2\n"
    before = source.replace("return 2", "return 1")
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    db = _FakeDB()
    db.rows["pytest_runtest_setup"] = {"A10-PyTorch-1/test_caller"}
    result = CoverageSelector(db, tmp_path, read_source=lambda _path: source).decide(
        ["conftest.py"], {"conftest.py": diff}
    )
    assert result.ok, result.reason
    assert result.skippable == {"A10-PyTorch": {"test_unrelated"}}


def test_deleting_shared_fixture_decorator_uses_preimage(tmp_path: Path) -> None:
    source = "import pytest\ndef caller():\n    return 2\n"
    before = 'import pytest\n@pytest.fixture(scope="session")\ndef caller():\n    return 2\n'
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    result = CoverageSelector(_FakeDB(), tmp_path, read_source=lambda _path: source).decide(
        ["conftest.py"], {"conftest.py": diff}
    )
    assert not result.ok
    assert not result.skippable


@pytest.mark.parametrize(
    "body",
    [
        "global cached\n    cached = 2\n    return cached",
        "CACHE['value'] = 2\n    return CACHE['value']",
        "CACHE.update(value=2)\n    return CACHE['value']",
    ],
)
def test_persistent_test_helper_state_declines(tmp_path: Path, body: str) -> None:
    source = f"CACHE = {{}}\ndef caller():\n    {body}\n"
    before = source.replace("2", "1")
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    result = CoverageSelector(_FakeDB(), tmp_path, read_source=lambda _path: source).decide(
        ["tests/test_common/helper.py"], {"tests/test_common/helper.py": diff}
    )
    assert not result.ok
    assert "stateful helper" in result.reason
    assert not result.skippable


@pytest.mark.parametrize(
    "declaration",
    [
        'fx = pytest.fixture\n@fx(scope="session")',
        "@custom_fixture",
    ],
)
def test_unresolved_or_aliased_fixture_decorator_declines(tmp_path: Path, declaration: str) -> None:
    source = f"import pytest\n{declaration}\ndef caller():\n    return 2\n"
    before = source.replace("return 2", "return 1")
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    result = CoverageSelector(_FakeDB(), tmp_path, read_source=lambda _path: source).decide(
        ["conftest.py"], {"conftest.py": diff}
    )
    assert not result.ok
    assert "shared test infrastructure" in result.reason
    assert not result.skippable


@pytest.mark.parametrize(
    "receiver, declaration",
    [
        ("cls", "@classmethod\n    "),
        ("self", ""),
        ("FixtureMixin", "@staticmethod\n    "),
        ("alias", "@classmethod\n    "),
    ],
)
def test_shared_class_fixture_method_dependency_requires_sanity(
    tmp_path: Path, receiver: str, declaration: str
) -> None:
    """A shared fixture's later consumer has no execution row for its method."""
    parameter = "self" if receiver == "self" else "cls"
    build_parameter = "" if "staticmethod" in declaration else parameter
    source = (
        "import pytest\nclass FixtureMixin:\n"
        f"    {declaration}def build({build_parameter}):\n        return 2\n"
        '    @pytest.fixture(scope="class")\n'
        f"    def shared({parameter}):\n        alias = {parameter}\n"
        f"        return {receiver}.build()\n"
    )
    _assert_shared_dependency_requires_sanity(
        tmp_path, source, "FixtureMixin.build", "shared fixture"
    )


def _assert_shared_dependency_requires_sanity(
    tmp_path: Path, source: str, changed: str, reason: str
) -> None:
    path = "tests/test_common/helper.py"
    helper = tmp_path / path
    helper.parent.mkdir(parents=True, exist_ok=True)
    helper.write_text(source)
    before = source.replace("return 2", "return 1")
    assert before != source
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))

    class FirstConsumerDB(_FakeDB):
        def __init__(self) -> None:
            self.rows = {changed: {"A10-PyTorch-1/test_first"}}

        def tests_touching_file(self, _path: str) -> set[str]:
            return {"A10-PyTorch-1/test_first"}

        def known_by_family(self) -> dict[str, set[str]]:
            return {"A10-PyTorch": {"test_first", "test_second"}}

    result = CoverageSelector(FirstConsumerDB(), tmp_path).decide([path], {path: diff})

    assert not result.ok
    assert reason in result.reason
    assert not result.skippable
    pr = PRInputs(changed_files=[path], diffs={path: diff})
    tier, note = apply_coverage_tier(pr, [], set(), {}, YAMLIndex(), tmp_path, FirstConsumerDB())
    assert tier is not None, note
    assert reason in tier.detail["shared_state_sanity"][path]
    assert tier.detail["impacted"] == 1


@pytest.mark.parametrize(
    "assignment",
    [
        "VALUE = caller()",
        "VALUE: int = caller()",
        "VALUE = OTHER = caller()",
        "VALUE, OTHER = (caller(), 0)",
        "if True:\n    VALUE = caller()",
        "class Values:\n    VALUE = caller()",
        "VALUE = [caller() for _ in range(2)]",
        "VALUE = caller()\nALIAS = VALUE",
    ],
)
def test_initialized_helper_result_requires_sanity(tmp_path: Path, assignment: str) -> None:
    """Module/class initialization is reused even when imports occur inside tests."""
    source = f"def caller():\n    return 2\n{assignment}\n"
    reason = (
        "class initialization result"
        if assignment.startswith("class")
        else "module initialization result"
    )
    _assert_shared_dependency_requires_sanity(tmp_path, source, "caller", reason)


def test_imported_helper_initialization_requires_sanity(tmp_path: Path) -> None:
    path = "tests/test_common/helper.py"
    helper = tmp_path / path
    helper.parent.mkdir(parents=True)
    helper.write_text("def caller():\n    return 2\n")
    consumer = helper.with_name("values.py")
    consumer.write_text("from test_common.helper import caller as make\nVALUE = make()\n")
    source = helper.read_text()
    # The changed function has rows only for the first test importing values.
    _assert_shared_dependency_requires_sanity(
        tmp_path, source, "caller", "module initialization result"
    )


@pytest.mark.parametrize(
    "source, changed",
    [
        (
            "def caller():\n    return 2\ndef use():\n    value = caller()\n    return value\n",
            "caller",
        ),
        (
            "def caller():\n    return 2\ndef other():\n    return 10\nVALUE = other()\n",
            "caller",
        ),
        (
            "import pytest\nclass Helpers:\n"
            "    def caller(self):\n        return 2\n"
            '    @pytest.fixture(scope="function")\n'
            "    def per_test(self):\n        return self.caller()\n"
            '    @pytest.fixture(scope="class")\n'
            "    def shared(self):\n        return 10\n",
            "Helpers.caller",
        ),
    ],
)
def test_unrelated_initialization_and_per_test_method_calls_remain_eligible(
    tmp_path: Path, source: str, changed: str
) -> None:
    before = source.replace("return 2", "return 1")
    diff = "".join(difflib.unified_diff(before.splitlines(True), source.splitlines(True)))
    db = _FakeDB()
    db.rows[changed] = {"A10-PyTorch-1/test_caller"}
    result = CoverageSelector(db, tmp_path, read_source=lambda _path: source).decide(
        ["tests/test_common/helper.py"], {"tests/test_common/helper.py": diff}
    )
    assert result.ok, result.reason
    assert result.skippable == {"A10-PyTorch": {"test_unrelated"}}


@pytest.mark.parametrize("receiver", ["self", "type(self)", "super()"])
def test_inherited_shared_fixture_method_requires_sanity(tmp_path: Path, receiver: str) -> None:
    source = (
        "import pytest\nclass Base:\n"
        "    @classmethod\n    def build(cls):\n        return 2\n"
        "class FixtureMixin(Base):\n"
        '    @pytest.fixture(scope="class")\n'
        f"    def shared(self):\n        return {receiver}.build()\n"
    )
    _assert_shared_dependency_requires_sanity(tmp_path, source, "Base.build", "shared fixture")


def test_shared_base_fixture_dispatches_to_changed_override(tmp_path: Path) -> None:
    source = (
        "import pytest\nclass Base:\n"
        "    def build(self):\n        return 0\n"
        '    @pytest.fixture(scope="class")\n'
        "    def shared(self):\n        return self.build()\n"
        "class Derived(Base):\n    def build(self):\n        return 2\n"
    )
    _assert_shared_dependency_requires_sanity(tmp_path, source, "Derived.build", "shared fixture")


def test_shared_fixture_using_imported_base_requires_sanity(tmp_path: Path) -> None:
    consumer = tmp_path / "tests/conftest.py"
    consumer.parent.mkdir(parents=True)
    consumer.write_text(
        "import pytest\nfrom test_common.helper import Base as Parent\n"
        "class FixtureMixin(Parent):\n"
        '    @pytest.fixture(scope="class")\n'
        "    def shared(self):\n        return self.build()\n"
    )
    source = "class Base:\n    def build(self):\n        return 2\n"
    _assert_shared_dependency_requires_sanity(tmp_path, source, "Base.build", "shared fixture")


def test_unresolved_production_reference_keeps_registered_tests() -> None:
    path = "tensorrt_llm/example.py"
    result = CoverageSelector(
        _ExternalTestReferenceDB(),
        REPO_ROOT,
        read_source=lambda _: "VALUE = 2\n",
        external_reference_paths=lambda _path, names: {
            name: {"tensorrt_llm/consumer.py", "tests/unittest/pkg/test_consumer.py"}
            for name in names
        },
        import_sanity_files={path},
    ).decide([path], {path: "@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"})
    assert result.ok
    assert result.import_sanity_files == {path}
    assert len(result.impacted["B300-PyTorch"]) == 2
    assert result.impacted["CPU-Generic-x86"] == {
        "test_unittests.py::test_unittests_v2[unittest/pkg]"
    }


@pytest.mark.parametrize("old_present", [False, True])
def test_missing_import_target_requires_full_run_even_with_sanity(
    tmp_path: Path, old_present: bool
) -> None:
    path, diff = _write_import_replacement_files(
        tmp_path, include_old_binding=old_present, include_new_helper=not old_present
    )
    result = CoverageSelector(_ImportReplacementDB(), tmp_path, import_sanity_files={path}).decide(
        [path], {path: diff}
    )
    assert not result.ok
    assert "import-executed change" in result.reason
    assert ("new_helper" if old_present else "old_helper") in result.reason


@pytest.mark.parametrize(
    "path",
    [
        "jenkins/scripts/run_tests.py",
        "jenkins/scripts/ci_test_runner/execution.py",
        "setup.py",
        "cpp/kernels/fmha_v2/setup.py",
        "tests/helper.py",
    ],
)
def test_wider_collection_does_not_expand_selection_scope(tmp_path: Path, path: str) -> None:
    class CoveredDB(_FakeDB):
        def file_has_touch_rows(self, file: str) -> bool:
            return True

    reason = f"non-core-Python residual file: {path}"
    result = CoverageSelector(CoveredDB(), tmp_path).decide([path], {})
    assert not result.ok
    assert result.reason == reason
    residual, note = coverage_preflight(PRInputs(changed_files=[path], diffs={}), [], set())
    assert residual == [path]
    assert note == f"coverage tier declined: {reason}"
