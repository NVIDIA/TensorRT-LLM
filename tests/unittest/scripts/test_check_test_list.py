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
"""Unit tests for scripts/check_test_list.py AST-based param-ID validation.

These are pure-Python (no GPU, no built wheel) and are marked ``cpu_only`` so
they run on the CPU CI stage.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_test_list.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("check_test_list", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("quote", ["", "'", '"'])
def test_collect_multinode_yaml_entries(mod, tmp_path, quote):
    path = tmp_path / "multinode.yml"
    path.write_text(
        "tests:\n"
        f"  - case: {quote}accuracy/test_model.py::TestModel::test_accuracy[baseline]{quote}\n"
        "    launch:\n"
        "      mode: mpi\n"
        "      world_size: 16\n"
        f"  - case: {quote}test_e2e.py::test_disagg{quote}\n"
        "    launch:\n"
        "      mode: per_node\n"
        "      nodes: 2\n"
        "      tasks_per_node: 1\n"
        "      gpus_per_node: 4\n",
        encoding="utf-8",
    )
    entries, malformed = mod.collect_entries(str(tmp_path))
    assert not malformed
    assert dict(entries) == {
        ("accuracy/test_model.py", "TestModel", "test_accuracy", "baseline"): [f"{path}:2"],
        ("test_e2e.py", None, "test_disagg", None): [f"{path}:6"],
    }


@pytest.mark.parametrize("value", ["", "   ", "''", '""', "'   '", '"   "'])
def test_collect_multinode_yaml_blank_case(mod, tmp_path, value):
    path = tmp_path / "multinode.yml"
    path.write_text(f"tests:\n  - case: {value}\n", encoding="utf-8")
    entries, malformed = mod.collect_entries(str(tmp_path))
    assert not entries
    assert malformed == [f"{path}:2: case: {value}".rstrip()]


def _index(mod, tmp_path, src: str, name: str = "mod_under_test.py"):
    """Write ``src`` to a temp file and return build_ast_index's result."""
    p = tmp_path / name
    p.write_text(src, encoding="utf-8")
    return mod.build_ast_index(str(p))


def _valid_ids(mod, tmp_path, src: str, func: str = "test_f"):
    classes, _top, top_nodes, _cmn, consts = _index(mod, tmp_path, src)
    return mod._compute_valid_param_ids(top_nodes[func], None, consts)


# --------------------------------------------------------------------------
# _compute_valid_param_ids / _get_parametrize_ids
# --------------------------------------------------------------------------


def test_literal_list_ids(mod, tmp_path):
    src = 'import pytest\n@pytest.mark.parametrize("x", ["a", "b"])\ndef test_f(x): pass\n'
    assert _valid_ids(mod, tmp_path, src) == {"a", "b"}


def test_explicit_ids_kwarg(mod, tmp_path):
    # Non-literal argvalues, but explicit string ids= make it resolvable.
    src = (
        "import pytest\n"
        '@pytest.mark.parametrize("x", [object(), object()], '
        'ids=["a", "b"])\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) == {"a", "b"}


def test_callable_ids_kwarg_punts(mod, tmp_path):
    src = (
        "import pytest\n"
        '@pytest.mark.parametrize("x", [1, 2], ids=lambda v: str(v))\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_pytest_param_id(mod, tmp_path):
    src = (
        "import pytest\n"
        '@pytest.mark.parametrize("a,b", '
        '[pytest.param(1, 2, id="p"), pytest.param(3, 4, id="q")])\n'
        "def test_f(a, b): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) == {"p", "q"}


def test_multi_arg_tuple_rows(mod, tmp_path):
    # pytest joins per-arg scalar IDs with "-".
    src = (
        "import pytest\n"
        '@pytest.mark.parametrize("a,b", [(1, "x"), (2, "y")])\n'
        "def test_f(a, b): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) == {"1-x", "2-y"}


def test_single_argname_tuple_value_punts(mod, tmp_path):
    # A tuple bound to ONE argname gets a positional "x0" ID we cannot
    # reproduce statically — must punt, not guess.
    src = 'import pytest\n@pytest.mark.parametrize("x", [(1, 2), (3, 4)])\ndef test_f(x): pass\n'
    assert _valid_ids(mod, tmp_path, src) is None


def test_non_scalar_tuple_element_punts(mod, tmp_path):
    src = (
        'import pytest\n@pytest.mark.parametrize("a,b", [(1, object())])\ndef test_f(a, b): pass\n'
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_id_collision_punts(mod, tmp_path):
    # pytest would suffix the duplicate as "a0"/"a1"; we cannot, so punt.
    src = 'import pytest\n@pytest.mark.parametrize("x", ["a", "a"])\ndef test_f(x): pass\n'
    assert _valid_ids(mod, tmp_path, src) is None


def test_stacked_decorators_product(mod, tmp_path):
    src = (
        "import pytest\n"
        '@pytest.mark.parametrize("x", ["a", "b"])\n'
        '@pytest.mark.parametrize("y", ["c", "d"])\n'
        "def test_f(x, y): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) == {"c-a", "c-b", "d-a", "d-b"}


def test_no_parametrize_returns_empty(mod, tmp_path):
    src = "def test_f(): pass\n"
    assert _valid_ids(mod, tmp_path, src) == set()


# --------------------------------------------------------------------------
# module-level constant resolution (build_ast_index + Name following)
# --------------------------------------------------------------------------


def test_name_argvalues_resolved(mod, tmp_path):
    src = (
        "import pytest\n"
        'PARAMS = ["a", "b"]\n'
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) == {"a", "b"}


def test_name_transitive_resolved(mod, tmp_path):
    src = (
        "import pytest\n"
        'BASE = ["a", "b"]\n'
        "PARAMS = BASE\n"
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) == {"a", "b"}


def test_reassigned_name_dropped(mod, tmp_path):
    # Assigned twice -> unsound to resolve -> punt.
    src = (
        "import pytest\n"
        'PARAMS = ["a"]\n'
        'PARAMS = ["b"]\n'
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_augassigned_name_dropped(mod, tmp_path):
    src = (
        "import pytest\n"
        'PARAMS = ["a"]\n'
        'PARAMS += ["b"]\n'
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_call_argvalues_punts(mod, tmp_path):
    src = (
        "import pytest\n"
        'def gen(): return ["a"]\n'
        '@pytest.mark.parametrize("x", gen())\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_build_ast_index_module_consts(mod, tmp_path):
    src = "SINGLE = [1]\nDOUBLE = [1]\nDOUBLE = [2]\nAUG = [1]\nAUG += [2]\n"
    _c, _t, _tn, _cmn, consts = _index(mod, tmp_path, src)
    assert "SINGLE" in consts
    assert "DOUBLE" not in consts
    assert "AUG" not in consts


# --------------------------------------------------------------------------
# validate_test_lists end-to-end (errors vs unverifiable buckets)
# --------------------------------------------------------------------------


def _make_layout(tmp_path, source: str, list_lines: list[str]):
    """Create a defs source file + a test-list dir; return (lists_dir, base)."""
    base = tmp_path / "tests" / "integration" / "defs"
    base.mkdir(parents=True)
    (base / "test_sample.py").write_text(source, encoding="utf-8")
    lists_dir = tmp_path / "lists"
    lists_dir.mkdir()
    (lists_dir / "l0_sample.txt").write_text("\n".join(list_lines) + "\n", encoding="utf-8")
    return str(lists_dir), str(base)


def test_validate_flags_invalid_id(mod, tmp_path):
    source = 'import pytest\n@pytest.mark.parametrize("x", ["a", "b"])\ndef test_f(x): pass\n'
    lists_dir, base = _make_layout(tmp_path, source, ["test_sample.py::test_f[zzz]"])
    errors, unverifiable, accepted, rejected = mod.validate_test_lists(lists_dir, base)
    assert any("INVALID PARAMETRIZE ID" in e for e in errors)
    assert unverifiable == []
    assert accepted == []
    assert rejected == [("test_sample.py", None, "test_f", "zzz")]


def test_validate_accepts_valid_id(mod, tmp_path):
    source = (
        "import pytest\n"
        'PARAMS = ["a", "b"]\n'
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    lists_dir, base = _make_layout(tmp_path, source, ["test_sample.py::test_f[a]"])
    errors, unverifiable, accepted, rejected = mod.validate_test_lists(lists_dir, base)
    assert errors == []
    assert unverifiable == []
    assert accepted == [("test_sample.py", None, "test_f", "a")]
    assert rejected == []


def test_validate_reports_unverifiable(mod, tmp_path):
    source = (
        "import pytest\n"
        '@pytest.mark.parametrize("x", [1, 2], ids=lambda v: str(v))\n'
        "def test_f(x): pass\n"
    )
    lists_dir, base = _make_layout(tmp_path, source, ["test_sample.py::test_f[1]"])
    errors, unverifiable, accepted, rejected = mod.validate_test_lists(lists_dir, base)
    assert errors == []
    assert len(unverifiable) == 1
    rel, cls, func, pid, reason, _refs = unverifiable[0]
    assert func == "test_f" and pid == "1"
    assert reason == "ids=callable-or-nonliteral"
    # An unverifiable entry is neither accepted nor rejected -- it has no static
    # verdict, so it must not enter the parity buckets.
    assert accepted == []
    assert rejected == []


def test_write_unverifiable_report(mod, tmp_path):
    unverifiable = [
        ("dir/test_a.py", None, "test_f", "p1", "argvalues=call-result", ["lists/l0.txt:3"]),
    ]
    out = tmp_path / "report.txt"
    mod.write_unverifiable_report(unverifiable, str(out))
    text = out.read_text(encoding="utf-8")
    assert "argvalues=call-result" in text
    assert "dir/test_a.py::test_f[p1]" in text


# --------------------------------------------------------------------------
# validate <-> collection parity (compute_parity / load_collectable_entries)
# --------------------------------------------------------------------------


def test_compute_parity_all_collectable(mod):
    accepted = [("test_a.py", None, "test_f", "a"), ("test_a.py", "TestC", "test_g", "b")]
    collectable = set(accepted)
    false_confidence, false_alarm = mod.compute_parity(accepted, [], collectable)
    assert false_confidence == []
    assert false_alarm == []


def test_compute_parity_false_confidence(mod):
    # Accepted by --validate but pytest cannot collect it -> gate-worthy.
    accepted = [("test_a.py", None, "test_f", "a"), ("test_a.py", None, "test_f", "ghost")]
    collectable = {("test_a.py", None, "test_f", "a")}
    false_confidence, false_alarm = mod.compute_parity(accepted, [], collectable)
    assert false_confidence == [("test_a.py", None, "test_f", "ghost")]
    assert false_alarm == []


def test_compute_parity_false_alarm(mod):
    # Rejected by --validate but pytest does collect it -> resolver too strict.
    rejected = [("test_a.py", None, "test_f", "real")]
    collectable = {("test_a.py", None, "test_f", "real")}
    false_confidence, false_alarm = mod.compute_parity([], rejected, collectable)
    assert false_confidence == []
    assert false_alarm == [("test_a.py", None, "test_f", "real")]


def test_compute_parity_rejected_not_collectable_is_silent(mod):
    # Rejected and genuinely not collectable -> validator was right; no parity
    # finding in either bucket.
    rejected = [("test_a.py", None, "test_f", "zzz")]
    false_confidence, false_alarm = mod.compute_parity([], rejected, set())
    assert false_confidence == []
    assert false_alarm == []


def test_load_collectable_entries_reads_both_lists(mod, tmp_path):
    (tmp_path / "l0_test.txt").write_text(
        "accuracy/test_x.py::TestA::test_f[a]\n"
        "# a comment line\n"
        "full:GH200/accuracy/test_x.py::test_g[b] TIMEOUT 90\n",
        encoding="utf-8",
    )
    (tmp_path / "qa_test.txt").write_text("accuracy/test_y.py::test_h[c]\n", encoding="utf-8")
    collectable = mod.load_collectable_entries(str(tmp_path))
    assert collectable == {
        ("accuracy/test_x.py", "TestA", "test_f", "a"),
        # full:GH200/ hardware prefix and the trailing TIMEOUT marker are
        # normalized away by parse_test_entry, matching the validator's tuples.
        ("accuracy/test_x.py", None, "test_g", "b"),
        ("accuracy/test_y.py", None, "test_h", "c"),
    }


def test_load_collectable_entries_missing_returns_none(mod, tmp_path):
    assert mod.load_collectable_entries(str(tmp_path)) is None


def test_verify_qa_test_lists_clears_stale_file(mod, tmp_path, monkeypatch):
    """A pre-existing qa_test.txt must not leak stale IDs into parity.

    verify_qa_test_lists opens qa_test.txt in append mode, so without the
    up-front removal a stale entry left by an earlier checkout or a retried run
    would survive and be treated as collectable by compute_parity -- letting a
    now-invalid static acceptance falsely pass the parity gate. Stub the runtime
    pytest --co / shell calls, keep the file I/O real, and assert the stale line
    is gone and only the current QA def list's entries remain.
    """
    llm_src = tmp_path
    qa_dir = llm_src / "tests" / "integration" / "test_lists" / "qa"
    qa_dir.mkdir(parents=True)
    qa_def = qa_dir / "l0_a10.txt"
    qa_def.write_text("accuracy/test_new.py::test_current[a] TIMEOUT 90\n", encoding="utf-8")
    # Stale artifact from an earlier run, in the append target.
    (llm_src / "qa_test.txt").write_text("accuracy/test_old.py::test_stale[b]\n", encoding="utf-8")

    # Stub the runtime pytest --co and the rm/ls shell-outs; the real removal
    # and append file I/O is what we exercise.
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(mod.subprocess, "check_output", lambda *a, **k: f"{qa_def}\n".encode())

    mod.verify_qa_test_lists(str(llm_src))

    result = (llm_src / "qa_test.txt").read_text().splitlines()
    assert "accuracy/test_old.py::test_stale[b]" not in result
    assert result == ["accuracy/test_new.py::test_current[a]"]


def test_verify_qa_yaml_membership_and_waives(mod, tmp_path, monkeypatch):
    qa_dir = tmp_path / "tests" / "integration" / "test_lists" / "qa"
    qa_dir.mkdir(parents=True)
    case = "accuracy/test_llm_api_pytorch.py::TestQwen3_8_2_4T_A95B::test_fp8_tp16_mtp3_trtllm"
    (qa_dir / "multinode.yml").write_text(
        f"defaults:\n  launch:\n    mode: mpi\n    world_size: 16\ntests:\n  - case: '{case}'\n",
        encoding="utf-8",
    )
    (qa_dir.parent / "waives.txt").write_text(f"{case} SKIP reason\n", encoding="utf-8")
    collected = []

    def collect(llm_src, path):
        collected.extend(Path(path).read_text().splitlines())

    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(mod, "_run_collection_pytest", collect)
    mod.verify_qa_test_lists(str(tmp_path))
    assert collected == [case]
    assert (tmp_path / "qa_test.txt").read_text().splitlines() == [case]
    assert mod.load_collectable_entries(str(tmp_path)) == {mod.parse_test_entry(case)}
    mod.verify_waive_list(str(tmp_path), mod.argparse.Namespace(l0=False, qa=True))
    assert not (tmp_path / "nonexits_cases.json").exists()


@pytest.mark.parametrize(
    "content",
    ["", "[]\n", "test: []\n", "tests: null\n", "tests: {}\n", "tests: invalid\n"],
    ids=["empty", "sequence", "misspelled-key", "null-tests", "mapping-tests", "scalar-tests"],
)
def test_verify_qa_yaml_rejects_invalid_structure(mod, tmp_path, monkeypatch, content):
    qa_dir = tmp_path / "tests" / "integration" / "test_lists" / "qa"
    qa_dir.mkdir(parents=True)
    test_list = qa_dir / "invalid.yml"
    test_list.write_text(content, encoding="utf-8")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: None)

    with pytest.raises(ValueError, match="expected a mapping with a 'tests' list") as exc:
        mod.verify_qa_test_lists(str(tmp_path))

    assert str(test_list) in str(exc.value)


@pytest.mark.parametrize(
    "content",
    [
        "invalid:\n  - test: []\n",
        "invalid:\n  - tests: null\n",
        "invalid:\n  - tests: [123]\n",
        "tests:\n  - test: test_sample.py::test_case\n",
    ],
)
def test_verify_qa_yaml_rejects_invalid_entries(mod, tmp_path, monkeypatch, content):
    qa_dir = tmp_path / "tests" / "integration" / "test_lists" / "qa"
    qa_dir.mkdir(parents=True)
    (qa_dir / "invalid.yml").write_text(content, encoding="utf-8")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: None)

    with pytest.raises(ValueError, match="Invalid QA test list"):
        mod.verify_qa_test_lists(str(tmp_path))


@pytest.mark.parametrize("filename", ["llm_config_database.yml", "llm_spark_func.yml"])
def test_verify_qa_grouped_yaml(mod, tmp_path, monkeypatch, filename):
    import yaml

    source = REPO_ROOT / "tests" / "integration" / "test_lists" / "qa" / filename
    qa_dir = tmp_path / "tests" / "integration" / "test_lists" / "qa"
    qa_dir.mkdir(parents=True)
    (qa_dir / filename).write_text(source.read_text(), encoding="utf-8")
    data = yaml.safe_load(source.read_text())
    expected = [
        case
        for group in data[Path(filename).stem]
        for case in group["tests"]
        if not case.startswith("perf/")
    ]
    collected = []

    def collect(llm_src, path):
        collected.extend(Path(path).read_text().splitlines())

    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(mod, "_run_collection_pytest", collect)
    mod.verify_qa_test_lists(str(tmp_path))

    assert collected == expected
    result = tmp_path / "qa_test.txt"
    assert (result.read_text().splitlines() if result.exists() else []) == expected


def test_list_test_db_names(mod, tmp_path):
    """Entries from every block are merged, deduplicated and sorted; dynamic perf lists are skipped."""
    (tmp_path / "l0_a.yml").write_text(
        "version: 0.0.1\n"
        "l0_a:\n"
        "- condition: {terms: {stage: pre_merge}}\n"
        "  tests:\n"
        "  - b.py::test_b ISOLATION\n"
        "  - a.py::test_a[x] TIMEOUT (60)\n"
        "- condition: {terms: {stage: post_merge}}\n"
        "  tests:\n"
        "  - b.py::test_b ISOLATION\n",
        encoding="utf-8",
    )
    (tmp_path / "l0_perf_sanity.yml").write_text(
        "version: 0.0.1\nl0_ps:\n- condition: {}\n  tests:\n  - perf/test_s.py::test_s\n",
        encoding="utf-8",
    )
    (tmp_path / "llm_perf_core.yml").write_text(
        "l0_p:\n- tests:\n  - perf/test_p.py::test_p\n", encoding="utf-8"
    )

    assert mod.list_test_db_names(str(tmp_path)) == [
        "a.py::test_a[x] TIMEOUT (60)",
        "b.py::test_b ISOLATION",
        "perf/test_s.py::test_s",
    ]


VALID_BLOCK = "- condition: {}\n  tests: [a.py::test_a]\n"


@pytest.mark.parametrize(
    "files, error",
    [
        pytest.param(
            {
                "l0_a.yml": "version: 0.0.1\n"
                "l0_a:\n"
                "- condition: {}\n"
                "  tests: [a.py::test_a]\n"
                "  tests: [a.py::test_b]\n"
            },
            "duplicate key 'tests'",
            id="duplicate-key",
        ),
        pytest.param(
            {"l0_a.yml": "l0_a:\n" + VALID_BLOCK},
            "version must be '0.0.1', got None",
            id="missing-version",
        ),
        pytest.param(
            {"l0_a.yml": "version: 0.0.2\nl0_a:\n" + VALID_BLOCK},
            "version must be '0.0.1', got '0.0.2'",
            id="unsupported-version",
        ),
        pytest.param(
            {
                "l0_a.yml": "version: 0.0.1\nl0_a:\n" + VALID_BLOCK,
                "l0_b.yml": "version: 0.0.1\nl0_a:\n" + VALID_BLOCK,
            },
            "context 'l0_a' is already defined in",
            id="context-in-two-files",
        ),
        pytest.param(
            {"l0_a.yml": "version: 0.0.1\nl0_a:\n  tests: [a.py::test_a]\n"},
            "context 'l0_a' must be a list of blocks",
            id="context-not-a-list",
        ),
        pytest.param(
            {"l0_a.yml": "version: 0.0.1\nl0_a:\n- a.py::test_a\n"},
            "context 'l0_a' has a non-mapping block",
            id="block-not-a-mapping",
        ),
        pytest.param(
            {"l0_a.yml": "- a.py::test_a\n"},
            "expected a mapping at the top level",
            id="top-level-not-a-mapping",
        ),
        pytest.param(
            {"l0_a.yml": "version: 0.0.1\nl0_a:\n- tests: [a.py::test_a]\n"},
            "context 'l0_a' has a block without 'condition'",
            id="block-without-condition",
        ),
        pytest.param(
            {"l0_a.yml": "version: 0.0.1\nl0_a:\n- condition: {}\n"},
            "context 'l0_a' has a block whose 'tests' is not a list",
            id="block-without-tests",
        ),
        pytest.param(
            {"l0_a.yml": "version: 0.0.1\nl0_a:\n- condition: {}\n  tests:\n"},
            "context 'l0_a' has a block whose 'tests' is not a list",
            id="block-with-null-tests",
        ),
    ],
)
def test_list_test_db_names_rejects_invalid_input(mod, tmp_path, files, error):
    """Input the test-db scheduler rejects fails here instead of being read leniently."""
    for name, content in files.items():
        (tmp_path / name).write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(error)):
        mod.list_test_db_names(str(tmp_path))


@pytest.mark.parametrize("condition", ["", "[]", "pre_merge"], ids=["null", "list", "scalar"])
def test_list_test_db_names_rejects_non_mapping_condition(mod, tmp_path, condition):
    path = tmp_path / "l0_a.yml"
    path.write_text(
        f"version: 0.0.1\nl0_a:\n- condition: {condition}\n  tests:\n  - a.py::test_a\n",
        encoding="utf-8",
    )
    error = f"{path}: context 'l0_a' has a block whose 'condition' is not a mapping"
    with pytest.raises(ValueError, match=re.escape(error)):
        mod.list_test_db_names(str(tmp_path))


@pytest.mark.parametrize(
    "condition, error",
    [
        ("{terms: [stage]}", "condition.terms must be a mapping"),
        ("{wildcards: gpu}", "condition.wildcards must be a mapping"),
        ("{ranges: [4]}", "condition.ranges must be a mapping"),
        ("{ranges: {system_gpu_count: 4}}", "condition.ranges.system_gpu_count must be a mapping"),
        ("{match_any: null}", "condition.match_any must be a list of mappings"),
        (
            "{match_any: {terms: {stage: pre_merge}}}",
            "condition.match_any must be a list of mappings",
        ),
        ("{match_none: excluded}", "condition.match_none must be a list of mappings"),
        ("{match_any: [null]}", "condition.match_any[0] must be a mapping"),
        ("{match_none: [pre_merge]}", "condition.match_none[0] must be a mapping"),
        (
            "{match_any: [{ranges: {system_gpu_count: null}}]}",
            "condition.match_any[0].ranges.system_gpu_count must be a mapping",
        ),
        (
            "{match_none: [{match_any: null}]}",
            "condition.match_none[0].match_any must be a list of mappings",
        ),
    ],
)
def test_list_test_db_names_rejects_malformed_nested_condition(mod, tmp_path, condition, error):
    path = tmp_path / "l0_a.yml"
    path.write_text(
        f"version: 0.0.1\nl0_a:\n- condition: {condition}\n  tests:\n  - a.py::test_a\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=re.escape(f"{path}: context 'l0_a' {error}")):
        mod.list_test_db_names(str(tmp_path))


@pytest.mark.parametrize(
    "condition",
    [
        "{terms: null, ranges: {}, wildcards: [], match_none: null}",
        "{ranges: {system_gpu_count: {ge: 4, le: 8}}}",
        "{match_any: [{terms: {stage: [pre_merge, post_merge]}}, {wildcards: {gpu: 'H*'}}]}",
        "{match_none: [{terms: {stage: post_merge}}, {ranges: {system_gpu_count: {lt: 4}}}]}",
    ],
)
def test_list_test_db_names_accepts_nested_conditions(mod, tmp_path, condition):
    (tmp_path / "l0_a.yml").write_text(
        f"version: 0.0.1\nl0_a:\n- condition: {condition}\n  tests:\n  - a.py::test_a\n",
        encoding="utf-8",
    )
    assert mod.list_test_db_names(str(tmp_path)) == ["a.py::test_a"]


def test_list_test_db_names_accepts_merge_overrides(mod, tmp_path):
    (tmp_path / "l0_a.yml").write_text(
        "version: 0.0.1\nl0_a:\n"
        "- &base\n"
        "  condition: &filters {terms: {stage: pre_merge}}\n"
        "  tests:\n  - a.py::test_a\n"
        "- &override\n"
        "  <<: *base\n"
        "  tests:\n  - b.py::test_b\n"
        "- <<: [*override, *base]\n"
        "- <<: *override\n"
        "  condition:\n"
        "    <<: *filters\n"
        "    terms: {stage: post_merge}\n",
        encoding="utf-8",
    )
    assert mod.list_test_db_names(str(tmp_path)) == ["a.py::test_a", "b.py::test_b"]


@pytest.mark.parametrize("override", ["", "  tests:\n  - c.py::test_c\n"])
def test_list_test_db_names_merge_precedence(mod, tmp_path, override):
    (tmp_path / "l0_a.yml").write_text(
        "version: 0.0.1\nl0_a:\n"
        "- <<:\n"
        "  - condition: {}\n    tests:\n    - a.py::test_a\n"
        "  - tests:\n    - b.py::test_b\n" + override,
        encoding="utf-8",
    )
    assert mod.list_test_db_names(str(tmp_path)) == ["c.py::test_c" if override else "a.py::test_a"]


@pytest.mark.parametrize(
    "block, duplicate",
    [
        (
            "- <<: {condition: {}, tests: [], tests: []}\n",
            "tests",
        ),
        (
            "- <<: {condition: {}, tests: []}\n  tests: []\n  tests: []\n",
            "tests",
        ),
        (
            "- <<: {condition: {}}\n  <<: {tests: []}\n",
            "<<",
        ),
    ],
)
def test_list_test_db_names_rejects_duplicate_explicit_keys_with_merge(
    mod, tmp_path, block, duplicate
):
    (tmp_path / "l0_a.yml").write_text("version: 0.0.1\nl0_a:\n" + block, encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"duplicate key {duplicate!r}")):
        mod.list_test_db_names(str(tmp_path))


# --------------------------------------------------------------------------
# module-const soundness against in-place mutation / rebinding
# --------------------------------------------------------------------------


def test_subscript_mutated_name_punts(mod, tmp_path):
    # NAME[i] = ... mutates in place without rebinding; must not be resolved.
    src = (
        "import pytest\n"
        'PARAMS = ["a", "b"]\n'
        'PARAMS[0] = "z"\n'
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_method_mutated_name_punts(mod, tmp_path):
    # NAME.append(...) may mutate in place; conservatively unresolved.
    src = (
        "import pytest\n"
        'PARAMS = ["a"]\n'
        'PARAMS.append("b")\n'
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_attribute_store_mutated_name_punts(mod, tmp_path):
    src = (
        "import pytest\n"
        "PARAMS = obj\n"
        "PARAMS.attr = 1\n"
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_for_rebound_name_punts(mod, tmp_path):
    src = (
        "import pytest\n"
        'PARAMS = ["a"]\n'
        "for PARAMS in other:\n    pass\n"
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_function_rebound_name_punts(mod, tmp_path):
    src = (
        "import pytest\n"
        'PARAMS = ["a"]\n'
        "def PARAMS(): pass\n"
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_class_rebound_name_punts(mod, tmp_path):
    src = (
        "import pytest\n"
        'PARAMS = ["a"]\n'
        "class PARAMS: pass\n"
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_deleted_name_punts(mod, tmp_path):
    src = (
        "import pytest\n"
        'PARAMS = ["a"]\n'
        "del PARAMS\n"
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    assert _valid_ids(mod, tmp_path, src) is None


def test_mutated_or_rebound_names_helper(mod, tmp_path):
    import ast

    src = (
        "import os\n"
        "import numpy as np\n"
        "A = [1]\n"
        "B = [1]\nB[0] = 2\n"
        "C = [1]\nC.append(2)\n"
        "D = 0\nD += 1\n"
        "for E in x:\n    pass\n"
        "with ctx() as F:\n    pass\n"
        "(G := 5)\n"
        "def H(): pass\n"
        "class I: pass\n"
        "J = [1]\ndel J\n"
    )
    unsafe = mod._mutated_or_rebound_names(ast.parse(src))
    # Rebound / mutated / imported / def / class / deleted names are unsafe;
    # the clean const A is not.
    assert {"B", "C", "D", "E", "F", "G", "H", "I", "J", "os", "np"} <= unsafe
    assert "A" not in unsafe


def test_validate_mutated_name_is_unverifiable_not_error(mod, tmp_path):
    # The soundness payoff: a mutated argvalues const must NOT produce a false
    # INVALID PARAMETRIZE ID; it becomes unverifiable instead.
    source = (
        "import pytest\n"
        'PARAMS = ["a"]\n'
        'PARAMS.append("b")\n'
        '@pytest.mark.parametrize("x", PARAMS)\n'
        "def test_f(x): pass\n"
    )
    lists_dir, base = _make_layout(tmp_path, source, ["test_sample.py::test_f[b]"])
    errors, unverifiable, _accepted, rejected = mod.validate_test_lists(lists_dir, base)
    assert errors == []
    assert rejected == []
    assert len(unverifiable) == 1
    assert unverifiable[0][:4] == ("test_sample.py", None, "test_f", "b")


def test_write_unverifiable_report_empty(mod, tmp_path):
    # --report-unverifiable must produce a file even with an empty result, so
    # automation can tell "empty" from "not run".
    out = tmp_path / "report.txt"
    mod.write_unverifiable_report([], str(out))
    assert out.exists()
    assert "0 unverifiable" in out.read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# test_unittests.py guardrail
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line, expected",
    [
        ("test_unittests.py::test_csa2_tensor_parallel", True),
        ("test_unittests.py::test_unittests_v2[unittest/foo/test_a.py]", True),
        ("full:GB200/test_unittests.py::test_custom", True),
        ("- test_unittests.py::test_custom", True),
        ('- "test_unittests.py"', True),
        ("- 'test_unittests.py'", True),
        ('- "test_unittests.py::test_custom"', True),
        ('- "test_unittests.py" # trailing comment', True),
        ("- case: 'test_unittests.py::test_custom'", True),
        ("test_unittests.py", True),
        ("full:GB200/test_unittests.py", True),
        ("./test_unittests.py::test_custom", True),
        ("sub/test_unittests.py::test_custom", False),
        ("unittest/_torch/multi_gpu/test_engram_sharding.py", False),
        ("# note about test_unittests.py", False),
        ("accuracy/test_other.py::test_unittests", False),
    ],
)
def test_is_direct_unittest_wrapper_entry(mod, line, expected):
    assert mod._is_direct_unittest_wrapper_entry(line) is expected


@pytest.mark.parametrize("line", ['- ""', '- "   "', "- ''", "- '   '", "- "])
def test_parse_test_entry_ignores_empty_quoted_list_scalars(mod, line):
    assert mod.parse_test_entry(line) is None


def test_validate_rejects_direct_unittest_wrapper_entries_and_extra_tests(mod, tmp_path):
    lists_dir, base = _make_layout(
        tmp_path,
        "def test_ok(): pass\n",
        ["test_sample.py::test_ok", "test_unittests.py::test_custom"],
    )
    wrapper = Path(base) / "test_unittests.py"
    wrapper.write_text(
        "def _helper(): pass\n"
        "def test_unittests_v2(case): pass\n"
        "def test_custom(): pass\n"
        "class TestExtra:\n"
        "    def test_m(self): pass\n",
        encoding="utf-8",
    )
    (Path(lists_dir) / "waives.txt").write_text(
        "full:GB200/test_unittests.py::test_waived SKIP (reason)\n",
        encoding="utf-8",
    )

    errors, _, _, _ = mod.validate_test_lists(lists_dir, base)
    assert any("UNEXPECTED TEST IN test_unittests.py: test_custom, TestExtra" in e for e in errors)
    assert any("DIRECT UNITTEST WRAPPER ENTRY: test_unittests.py::test_custom" in e for e in errors)
    assert any("DIRECT UNITTEST WRAPPER ENTRY: test_unittests.py::test_waived" in e for e in errors)

    wrapper.write_text(
        "def _helper(): pass\ndef test_unittests_v2(case): pass\n",
        encoding="utf-8",
    )
    (Path(lists_dir) / "l0_sample.txt").write_text("test_sample.py::test_ok\n", encoding="utf-8")
    (Path(lists_dir) / "waives.txt").write_text("", encoding="utf-8")

    errors, _, _, _ = mod.validate_test_lists(lists_dir, base)
    assert errors == []


def test_validate_rejects_bare_unittest_wrapper_entries(mod, tmp_path):
    lists_dir, base = _make_layout(
        tmp_path,
        "def test_ok(): pass\n",
        ["test_sample.py::test_ok"],
    )
    l0_yml = Path(lists_dir) / "l0_sample.yml"
    l0_yml.write_text(
        "version: 0.0.1\n"
        "l0_sample:\n"
        "- condition: {}\n"
        "  tests:\n"
        "  - unittest/_torch/multi_gpu/test_engram_sharding.py\n"
        "  - test_unittests.py\n",
        encoding="utf-8",
    )
    waives = Path(lists_dir) / "waives.txt"
    waives.write_text("full:GB200/test_unittests.py SKIP (reason)\n", encoding="utf-8")

    errors, _, _, _ = mod.validate_test_lists(lists_dir, base)
    bare_errors = [e for e in errors if "DIRECT UNITTEST WRAPPER ENTRY: test_unittests.py\n" in e]
    assert len(bare_errors) == 1
    assert f"{l0_yml}:6" in bare_errors[0]
    assert f"{waives}:1" in bare_errors[0]

    # Parsed wrapper entries must not also trigger the bare-entry diagnostic.
    l0_yml.write_text(
        "version: 0.0.1\n"
        "l0_sample:\n"
        "- condition: {}\n"
        "  tests:\n"
        "  - test_unittests.py::test_custom\n",
        encoding="utf-8",
    )
    waives.write_text("", encoding="utf-8")
    errors, _, _, _ = mod.validate_test_lists(lists_dir, base)
    assert not any("DIRECT UNITTEST WRAPPER ENTRY: test_unittests.py\n" in e for e in errors)
    assert any("DIRECT UNITTEST WRAPPER ENTRY: test_unittests.py::test_custom" in e for e in errors)

    # Quoted YAML scalars (bare or with ::) are also rejected by --validate.
    l0_yml.write_text(
        "version: 0.0.1\n"
        "l0_sample:\n"
        "- condition: {}\n"
        "  tests:\n"
        '  - "test_unittests.py"\n'
        "  - 'test_unittests.py::test_custom'\n",
        encoding="utf-8",
    )
    waives.write_text("", encoding="utf-8")
    errors, _, _, _ = mod.validate_test_lists(lists_dir, base)
    bare_quoted = [e for e in errors if "DIRECT UNITTEST WRAPPER ENTRY: test_unittests.py\n" in e]
    assert len(bare_quoted) == 1
    assert f"{l0_yml}:5" in bare_quoted[0]
    assert any(
        "DIRECT UNITTEST WRAPPER ENTRY: test_unittests.py::test_custom" in e and f"{l0_yml}:6" in e
        for e in errors
    )

    # Ordinary unittest/... entries remain valid.
    l0_yml.write_text(
        "version: 0.0.1\n"
        "l0_sample:\n"
        "- condition: {}\n"
        "  tests:\n"
        "  - unittest/_torch/multi_gpu/test_engram_sharding.py\n",
        encoding="utf-8",
    )
    errors, _, _, _ = mod.validate_test_lists(lists_dir, base)
    assert errors == []


def test_list_test_db_names_rejects_direct_unittest_wrapper(mod, tmp_path):
    (tmp_path / "l0_a.yml").write_text(
        "version: 0.0.1\nl0_a:\n- condition: {}\n  tests:\n  - test_unittests.py::test_custom\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="must register unit tests via 'unittest/\\.\\.\\.' entries"
    ):
        mod.list_test_db_names(str(tmp_path))


def test_verify_qa_and_waives_reject_direct_unittest_wrapper(mod, tmp_path, monkeypatch):
    qa_dir = tmp_path / "tests" / "integration" / "test_lists" / "qa"
    qa_dir.mkdir(parents=True)
    (qa_dir / "custom.txt").write_text("test_unittests.py::test_custom\n", encoding="utf-8")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(mod, "_run_collection_pytest", lambda *a, **k: None)

    with pytest.raises(ValueError, match="register unit tests via 'unittest/\\.\\.\\.' entries"):
        mod.verify_qa_test_lists(str(tmp_path))

    (qa_dir.parent / "waives.txt").write_text(
        "full:GB200/test_unittests.py::test_custom SKIP (reason)\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="waive unit tests via 'unittest/\\.\\.\\.' entries"):
        mod.verify_waive_list(str(tmp_path), mod.argparse.Namespace(l0=False, qa=False))


# --------------------------------------------------------------------------
# agg_unit_mem_df.csv rows
# --------------------------------------------------------------------------

_WORKER_FILE_HEADER = "unittest_case_name,gpu,parallel_factor,comment\n"


def _test_db_text(name: str, blocks) -> str:
    """Return a test-db file with one block for each (gte, lte, entries) in blocks."""
    text = f"version: 0.0.1\n{name[:-4]}:\n"
    for gte, lte, entries in blocks:
        text += (
            "- condition:\n"
            "    ranges:\n"
            "      system_gpu_count:\n"
            f"        gte: {gte}\n"
            f"        lte: {lte}\n"
            "  tests:\n" + "".join(f"  - {entry}\n" for entry in entries)
        )
    return text


def _worker_layout(
    tmp_path, rows: list[str], b200_entries: list[str], cpu_entries=(), b200_4gpu_entries=()
):
    """Create test-db files for B200, 4-GPU B200 and CPU, and a worker file.

    Return (lists_dir, base).
    """
    test_db = tmp_path / "lists" / "test-db"
    test_db.mkdir(parents=True)
    for name, gpus, entries in (
        ("l0_b200.yml", 1, b200_entries),
        ("l0_dgx_b200.yml", 4, b200_4gpu_entries),
        ("l0_cpu.yml", 0, cpu_entries),
    ):
        (test_db / name).write_text(_test_db_text(name, [(gpus, gpus, entries)]), encoding="utf-8")
    base = tmp_path / "defs"
    base.mkdir()
    (base / "agg_unit_mem_df.csv").write_text(
        _WORKER_FILE_HEADER + "".join(f"{row}\n" for row in rows), encoding="utf-8"
    )
    return str(test_db.parent), str(base)


def test_worker_rows_that_apply_to_entries_pass(mod, tmp_path):
    lists_dir, base = _worker_layout(
        tmp_path,
        [
            "unittest/a,NVIDIA B200,4,",
            '"unittest/b.py -k ""x or y""",NVIDIA B200,2,',
            "unittest/c/**,NVIDIA B200,8,",
            "unittest/d/**,CPU,8,",
        ],
        [
            "unittest/a --ignore=unittest/a/test_x.py TIMEOUT (30)",
            'unittest/b.py -k "x or y" ISOLATION',
            "unittest/c/sub/test_e.py::test_f # a comment",
        ],
        ["unittest/d"],
    )

    assert mod._validate_unittest_worker_rows(lists_dir, base) == []


@pytest.mark.parametrize(
    ("row", "error"),
    [
        ("unittest/gone,NVIDIA B200,4,", "UNUSED UNITTEST WORKER ROW"),
        ("unittest/a -k x,NVIDIA B200,4,", "UNUSED UNITTEST WORKER ROW"),
        ("unittest/empty/**,NVIDIA B200,4,", "UNUSED UNITTEST WORKER ROW"),
        ("unittest/a,NVIDIA H100,4,", "UNKNOWN UNITTEST WORKER GPU"),
        ("unittest/a,NVIDIA B200,0,", "INVALID UNITTEST WORKER ROW"),
        ("unittest/a,NVIDIA B200,four,", "INVALID UNITTEST WORKER FILE"),
    ],
)
def test_worker_row_errors(mod, tmp_path, row, error):
    lists_dir, base = _worker_layout(tmp_path, [row], ["unittest/a"])

    errors = mod._validate_unittest_worker_rows(lists_dir, base)

    assert len(errors) == 1
    assert errors[0].startswith(error)


def test_duplicate_and_ambiguous_worker_rows(mod, tmp_path):
    lists_dir, base = _worker_layout(
        tmp_path,
        [
            "unittest/a,NVIDIA B200,4,",
            "unittest/a --ignore=unittest/a/test_x.py,NVIDIA B200,8,",
            "unittest/a/**,NVIDIA B200,8,",
        ],
        ["unittest/a", "unittest/a/test_b.py"],
    )

    errors = mod._validate_unittest_worker_rows(lists_dir, base)

    assert [error.split(":")[0] for error in errors] == [
        "DUPLICATE UNITTEST WORKER ROW",
        "AMBIGUOUS UNITTEST WORKER ROWS",
    ]


def test_subtree_row_that_no_entry_selects_is_unused(mod, tmp_path):
    lists_dir, base = _worker_layout(
        tmp_path,
        [
            # Every entry below unittest/a has a row of its own.
            "unittest/a/test_x.py,NVIDIA B200,1,",
            "unittest/a/**,NVIDIA B200,8,",
            # The entries below unittest/m run only on 4-GPU stages, which do not inherit.
            "unittest/m/**,NVIDIA B200,8,",
            # The entry for the directory itself uses the row on 4-GPU stages too.
            "unittest/r/**,NVIDIA B200,8,",
        ],
        ["unittest/a/test_x.py"],
        b200_4gpu_entries=["unittest/m/test_y.py", "unittest/r --ignore=unittest/r/test_z.py"],
    )

    errors = mod._validate_unittest_worker_rows(lists_dir, base)

    assert [error.splitlines()[0].split(": ", 2)[-1] for error in errors] == [
        "'unittest/a/**' on 'NVIDIA B200'",
        "'unittest/m/**' on 'NVIDIA B200'",
    ]
    assert all(error.startswith("UNUSED UNITTEST WORKER ROW") for error in errors)


_QUOTED_TEST_DB_ITEMS = r"""
  - unittest/a.py -k "x" TIMEOUT (30) # comment
  - 'unittest/b.py -k ''y #1'''
  - "unittest/c.py -k \"z #2\" ISOLATION"  # comment
  - case: unittest/d.py
  - accuracy/test_e.py::test_f
"""


def test_test_db_unittest_entries_read_quoted_items(mod, tmp_path):
    test_db = tmp_path / "test-db"
    test_db.mkdir()
    path = test_db / "l0_quoted.yml"
    path.write_text(
        "version: 0.0.1\nl0_quoted:\n- condition: {}\n  tests:" + _QUOTED_TEST_DB_ITEMS,
        encoding="utf-8",
    )

    entries = [entry for entry, _ in mod._test_db_unittest_entries(str(test_db))["l0_quoted.yml"]]

    assert entries == [
        'unittest/a.py -k "x"',
        "unittest/b.py -k 'y #1'",
        'unittest/c.py -k "z #2"',
    ]
    yaml = pytest.importorskip("yaml")
    tests = yaml.safe_load(path.read_text(encoding="utf-8"))["l0_quoted"][0]["tests"]
    assert entries == [
        mod._TEST_DB_DIRECTIVES.sub("", test).strip()
        for test in tests
        if isinstance(test, str) and test.startswith("unittest/")
    ]


def test_subtree_row_that_only_a_multi_gpu_block_uses_is_unused(mod, tmp_path):
    lists_dir, base = _worker_layout(
        tmp_path,
        [
            # Used only below unittest/m, by a 4-GPU block of the GB300 file.
            "unittest/m/**,NVIDIA GB300,8,",
            # Used below unittest/n by the block for 1 to 4 GPUs.
            "unittest/n/**,NVIDIA GB300,8,",
        ],
        [],
    )
    (Path(lists_dir) / "test-db" / "l0_gb300.yml").write_text(
        _test_db_text(
            "l0_gb300.yml",
            [(1, 4, ["unittest/n/test_z.py"]), (4, 4, ["unittest/m/test_y.py"])],
        ),
        encoding="utf-8",
    )

    errors = mod._validate_unittest_worker_rows(lists_dir, base)

    assert [error.splitlines()[0] for error in errors] == [
        f"UNUSED UNITTEST WORKER ROW: {base}/agg_unit_mem_df.csv:2: "
        "'unittest/m/**' on 'NVIDIA GB300'"
    ]


def test_validate_test_lists_reports_unused_worker_rows(mod, tmp_path):
    lists_dir, base = _worker_layout(tmp_path, ["unittest/gone,NVIDIA B200,4,"], ["unittest/a"])

    errors, _, _, _ = mod.validate_test_lists(lists_dir, base)

    assert [error.split(":")[0] for error in errors] == ["UNUSED UNITTEST WORKER ROW"]


def test_validate_without_worker_file_skips_the_worker_check(mod, tmp_path):
    lists_dir, base = _worker_layout(tmp_path, [], ["unittest/a"])
    (Path(base) / "agg_unit_mem_df.csv").unlink()

    assert mod._validate_unittest_worker_rows(lists_dir, base) == []


def test_test_db_unittest_entries_read_lines_like_yaml(mod):
    """The line reader must see the unittest/ entries and GPU counts that YAML gives."""
    yaml = pytest.importorskip("yaml")
    test_db = REPO_ROOT / "tests" / "integration" / "test_lists" / "test-db"

    from_lines = mod._test_db_unittest_entries(str(test_db))

    for path in sorted(test_db.glob("*.yml")):
        from_yaml = []
        for key, blocks in yaml.safe_load(path.read_text(encoding="utf-8")).items():
            if key == "version" or not isinstance(blocks, list):
                continue
            for block in blocks:
                ranges = (block.get("condition") or {}).get("ranges") or {}
                gpus = ranges.get("system_gpu_count") or {}
                stage_kinds = tuple(
                    single_gpu_stage
                    for single_gpu_stage, possible in (
                        (True, gpus.get("gte", 0) <= 1),
                        (False, gpus.get("lte", 2) >= 2),
                    )
                    if possible
                )
                for test in block.get("tests") or []:
                    if isinstance(test, str) and test.startswith("unittest/"):
                        entry = mod._TEST_DB_DIRECTIVES.sub("", test).strip()
                        from_yaml.append((entry, stage_kinds))
        assert from_lines[path.name] == from_yaml, path.name
