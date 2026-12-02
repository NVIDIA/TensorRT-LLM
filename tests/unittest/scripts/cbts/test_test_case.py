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
"""Tests for `/bot run --test-case`: narrowing stage test lists and resolving tests to stages."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import YAMLIndex, normalize_test_id, parse_stages_from_groovy
from cbts.command import test_case as case_command
from cbts.command.test_case import select_test_cases, stage_family, write_test_case_test_db
from cbts.test_case import (
    entry_covers,
    keyword_expression_admits,
    main,
    narrow_test_list,
    normalize_requested_id,
    parse_test_cases,
    rewrite_entry,
    split_entry,
    stage_selects_unittest,
    unittest_cpu_only,
)

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]


# --- parsing requested ids ----------------------------------------------------------------


def test_parse_test_cases_splits_on_semicolons_and_newlines_only():
    raw = "a.py::t[x,y]; b.py::t\n\n# comment\na.py::t[x,y]"
    assert parse_test_cases(raw) == ["a.py::t[x,y]", "b.py::t"]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("accuracy/x.py::T::t[a]", "accuracy/x.py::T::t[a]"),
        ("full:A10/accuracy/x.py::T::t[a] SKIP (https://nvbugs/1)", "accuracy/x.py::T::t[a]"),
        ("'accuracy/x.py::T::t[a]'", "accuracy/x.py::T::t[a]"),
        ("tests/integration/defs/accuracy/x.py::t", "accuracy/x.py::t"),
        ("tests/unittest/_torch/a/test_b.py::t[p]", "unittest/_torch/a/test_b.py::t[p]"),
        (
            "A10-PyTorch-1/test_unittests.py::test_unittests_v2[unittest/_torch/a/test_b.py::t[p]]",
            "unittest/_torch/a/test_b.py::t[p]",
        ),
        ("unittest/_torch/attention/", "unittest/_torch/attention"),
        ("x.py::t[a b] TIMEOUT (90)", "x.py::t[a b]"),
    ],
)
def test_normalize_requested_id(raw, expected):
    assert normalize_requested_id(raw) == expected


def test_normalize_requested_id_matches_blocks_normalization():
    """The stdlib copy of the waive-annotation rules must agree with cbts.blocks."""
    for raw in [
        "full:DGX_H100/a.py::t[x] SKIP (https://nvbugs/1)",
        "a.py::t TIMEOUT (90)",
        "a.py::t ISOLATION",
        "a.py::t  # note",
    ]:
        assert normalize_requested_id(raw) == normalize_test_id(raw)


@pytest.mark.parametrize("raw", ["", "  ", 'unittest/_torch -k "foo"'])
def test_normalize_requested_id_rejects_empty_and_options(raw):
    with pytest.raises(ValueError):
        normalize_requested_id(raw)


def test_split_entry_keeps_bracketed_spaces_and_markers():
    assert split_entry('dir -k "kw" TIMEOUT (90)') == ("dir", ' -k "kw" TIMEOUT (90)')
    assert split_entry("x.py::t[a b] ISOLATION") == ("x.py::t[a b]", " ISOLATION")
    assert split_entry("x.py::t") == ("x.py::t", "")


# --- coverage ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expression, test_id, expected",
    [
        ("llama", "u/test_modeling_llama.py::t", True),
        ("LLAMA", "u/test_modeling_llama.py::t", True),
        ("not llama", "u/test_modeling_llama.py::t", False),
        ("CUTLASS and not None", "u/t.py::f[CUTLASS-fp8]", True),
        ("CUTLASS and not None", "u/t.py::f[CUTLASS-None]", False),
        ("(a or b) and not c", "u/t.py::f[b]", True),
        ("(a or b", "u/t.py::f[b]", None),
        ("a b", "u/t.py::f[b]", None),
    ],
)
def test_keyword_expression_admits(expression, test_id, expected):
    assert keyword_expression_admits(expression, test_id) is expected


@pytest.mark.parametrize(
    "entry, test_id, expected",
    [
        # Directory, file, class and exact entries cover their pytest subtree.
        ("unittest/_torch/attention", "unittest/_torch/attention/test_a.py::t[x]", True),
        ("unittest/_torch/attention/", "unittest/_torch/attention/test_a.py", True),
        ("unittest/_torch/attention", "unittest/_torch/attention_ext/test_a.py::t", False),
        ("accuracy/x.py::TestM", "accuracy/x.py::TestM::test_fp8[tp4]", True),
        ("accuracy/x.py::TestM", "accuracy/x.py::TestMX::test_fp8", False),
        ("accuracy/x.py::TestM::t[tp4] TIMEOUT (90)", "accuracy/x.py::TestM::t[tp4]", True),
        # A parametrized entry covers only that parametrization.
        ("accuracy/x.py::TestM::t[tp4]", "accuracy/x.py::TestM::t[tp8]", False),
        ("accuracy/x.py::TestM::t[tp4]", "accuracy/x.py::TestM::t", False),
        # -k must admit the test.
        ('unittest/_torch/modeling -k "modeling_llama"', "unittest/_torch/modeling/test_modeling_llama.py::t", True),
        ('unittest/_torch/modeling -k "modeling_llama"', "unittest/_torch/modeling/test_modeling_qwen.py::t", False),
        ('unittest/_torch/sampler -k "not test_slow"', "unittest/_torch/sampler/test_a.py::test_slow", False),
        # A directory request keeps the entry's -k for pytest to apply.
        ('unittest/_torch/modeling -k "modeling_llama"', "unittest/_torch/modeling", True),
        ('unittest/_torch -k "modeling_llama"', "unittest/_torch/modeling", True),
        # --ignore, --ignore-glob and --deselect exclude parts of the subtree.
        ("unittest/attn --ignore=unittest/attn/multi_gpu", "unittest/attn/multi_gpu/test_a.py::t", False),
        ("unittest/attn --ignore=unittest/attn/multi_gpu", "unittest/attn/test_a.py::t", True),
        ("unittest/m --ignore-glob=unittest/m/**/comm/*", "unittest/m/a/comm/test_c.py::t", False),
        ("unittest/m --deselect unittest/m/test_a.py::t", "unittest/m/test_a.py::t[x]", False),
    ],
)  # fmt: skip
def test_entry_covers(entry, test_id, expected):
    assert entry_covers(entry, test_id) is expected


def test_rewrite_entry_keeps_options_and_markers():
    entry = 'unittest/_torch/modeling -k "modeling_llama" TIMEOUT (90) ISOLATION'
    test_id = "unittest/_torch/modeling/test_modeling_llama.py::t[a]"
    assert rewrite_entry(entry, test_id) == f'{test_id} -k "modeling_llama" TIMEOUT (90) ISOLATION'


def test_narrow_prefers_the_most_specific_entry():
    entries = ["accuracy", "accuracy/x.py::TestM::t[tp4] TIMEOUT (180)", "other/y.py"]
    result = narrow_test_list(entries, ["accuracy/x.py::TestM::t[tp4]", "nope/z.py::t"])
    assert result.lines == ["accuracy/x.py::TestM::t[tp4] TIMEOUT (180)"]
    assert list(result.uncovered) == ["nope/z.py::t"]


# --- unit-test marker expressions ---------------------------------------------------------


def _write_unittest(root: Path, rel: str, source: str) -> None:
    path = root / "tests" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source))


def test_unittest_cpu_only(tmp_path: Path):
    _write_unittest(tmp_path, "unittest/a/test_gpu.py", "def test_x():\n    pass\n")
    _write_unittest(
        tmp_path,
        "unittest/a/test_module.py",
        "import pytest\npytestmark = [pytest.mark.cpu_only]\ndef test_x():\n    pass\n",
    )
    _write_unittest(
        tmp_path,
        "unittest/a/test_mixed.py",
        """\
        import pytest

        @pytest.mark.cpu_only
        def test_cpu():
            pass

        def test_gpu():
            pass

        class TestC:
            pytestmark = pytest.mark.cpu_only

            def test_m(self):
                pass

        class TestGpu:
            def test_m(self):
                pass

        @pytest.mark.parametrize("d", [pytest.param("cpu", marks=pytest.mark.cpu_only), "cuda"])
        def test_param(d):
            pass

        @pytest.mark.parametrize("n", [1, 2])
        @pytest.mark.parametrize("d", [pytest.param("h", id="host", marks=[pytest.mark.cpu_only]), "cuda"])
        def test_param_id(d, n):
            pass

        @pytest.mark.parametrize("d", [pytest.param(object(), marks=pytest.mark.cpu_only), "cuda"])
        def test_param_opaque(d):
            pass
        """,
    )
    assert unittest_cpu_only(tmp_path, "unittest/a/test_gpu.py::test_x") is False
    assert unittest_cpu_only(tmp_path, "unittest/a/test_module.py::test_x[p]") is True
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::test_cpu") is True
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::test_gpu") is False
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::TestC::test_m") is True
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::TestGpu") is False
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::TestGpu::test_m") is False
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::test_param[cpu]") is True
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::test_param[cuda]") is False
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::test_param") is None
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::test_param_id[host-2]") is True
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::test_param_id[cuda-1]") is False
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::test_param_opaque[cuda]") is None
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py") is None
    assert unittest_cpu_only(tmp_path, "unittest/a/test_mixed.py::test_missing") is None
    assert unittest_cpu_only(tmp_path, "unittest/a") is None
    assert unittest_cpu_only(tmp_path, "accuracy/x.py::t") is None


@pytest.mark.parametrize(
    "stage, cpu_only, expected",
    [
        ("CPU-Generic-x86-1", True, True),
        ("CPU-Generic-x86-1", False, False),
        ("A10-PyTorch-1", True, False),
        ("A10-PyTorch-1", False, True),
        ("A10-PyTorch-1", None, True),
        ("A10-PackageSanityCheck-PY312-UB2404", True, True),
    ],
)
def test_stage_selects_unittest(stage, cpu_only, expected):
    assert stage_selects_unittest(stage, cpu_only) is expected


# --- `python3 -m cbts.test_case narrow` -------------------------------------------------


def test_narrow_cli(tmp_path: Path, capsys):
    _write_unittest(tmp_path, "unittest/a/test_gpu.py", "def test_x():\n    pass\n")
    test_list = tmp_path / "l0_a10.txt"
    test_list.write_text("unittest/a TIMEOUT (60)\naccuracy/x.py::TestM")
    cases = tmp_path / "cases.txt"
    cases.write_text("unittest/a/test_gpu.py::test_x; accuracy/y.py::t")
    argv = ["narrow", "--test-list", str(test_list), "--test-cases-file", str(cases)]

    assert main(argv + ["--stage", "A10-PyTorch-1", "--repo-root", str(tmp_path)]) == 0
    assert test_list.read_text() == "unittest/a/test_gpu.py::test_x TIMEOUT (60)"
    assert "not running accuracy/y.py::t" in capsys.readouterr().out

    # The CPU stage's `-m cpu_only` would deselect the GPU test, so nothing is left to run.
    test_list.write_text("unittest/a")
    assert main(argv + ["--stage", "CPU-Generic-x86-1", "--repo-root", str(tmp_path)]) == 1
    assert test_list.read_text() == "unittest/a"


# --- resolving tests to stages --------------------------------------------------------------

_GROOVY = """\
    x86TestConfigs = [
        "A10-PyTorch-1": ["a10", "l0_a10", 1, 2],
        "A10-PyTorch-2": ["a10", "l0_a10", 2, 2],
        "A10-PyTorch-Post-Merge-1": ["a10", "l0_a10", 1, 1],
        "A10-PyTorch-PerfSanity-1": ["a10", "l0_a10", 1, 1],
        "CPU-Generic-x86-1": ["cpu", "l0_cpu", 1, 1],
        "DGX_H100-4_GPUs-PyTorch-1": ["dgx-h100-x4", "l0_dgx_h100", 1, 1, 4],
        "DGX_H100-4_GPUs-PyTorch-DeepSeek-1": ["dgx-h100-x4", "l0_dgx_h100", 1, 1, 4],
        "DGX_H100-4_GPUs-PyTorch-ModelExpress-OnDemand-1": ["dgx-h100-x4", "l0_dgx_h100", 1, 1, 4],
    ]
    SBSATestConfigs = [
        "CPU-Generic-arm-1": ["cpu", "l0_cpu", 1, 1],
    ]
"""

_TEST_DB = {
    "l0_a10.yml": {
        "version": "0.0.1",
        "l0_a10": [
            {
                "condition": {
                    "ranges": {"system_gpu_count": {"gte": 1, "lte": 1}},
                    "wildcards": {"gpu": ["*a10*"]},
                    "terms": {"stage": "pre_merge", "backend": "pytorch"},
                },
                "tests": [
                    "unittest/_torch/attention TIMEOUT (60)",
                    'unittest/_torch/modeling -k "modeling_llama"',
                    "accuracy/test_a.py::TestM::test_fp8[tp1]",
                ],
            },
            {
                "condition": {
                    "ranges": {"system_gpu_count": {"gte": 1, "lte": 1}},
                    "wildcards": {"gpu": ["*a10*"]},
                    "terms": {"stage": "post_merge", "backend": "pytorch"},
                },
                "tests": ["accuracy/test_a.py::TestPost"],
            },
            {
                # No stage term: matches pre-merge and Post-Merge stages alike.
                "condition": {"wildcards": {"gpu": ["*a10*"]}},
                "tests": ["examples/test_e.py"],
            },
        ],
    },
    "l0_cpu.yml": {
        "version": "0.0.1",
        "l0_cpu": [
            {
                "condition": {
                    "ranges": {"system_gpu_count": {"gte": 0, "lte": 0}},
                    "wildcards": {"cpu": "x86_64"},
                },
                "tests": ["unittest/_torch/cpu_x86"],
            },
            {
                "condition": {"ranges": {"system_gpu_count": {"gte": 0, "lte": 0}}},
                "tests": ["unittest/_torch/attention"],
            },
        ],
    },
    "l0_dgx_h100.yml": {
        "version": "0.0.1",
        "l0_dgx_h100": [
            {
                "condition": {
                    "ranges": {"system_gpu_count": {"gte": 4, "lte": 4}},
                    "terms": {"stage": "pre_merge", "backend": "pytorch"},
                },
                "tests": ["accuracy/test_multi.py::TestBig"],
            },
        ],
    },
}


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    test_db = tmp_path / "tests/integration/test_lists/test-db"
    test_db.mkdir(parents=True)
    for name, data in _TEST_DB.items():
        (test_db / name).write_text(yaml.safe_dump(data, sort_keys=False))
    groovy = tmp_path / "jenkins/L0_Test.groovy"
    groovy.parent.mkdir(parents=True)
    groovy.write_text(textwrap.dedent(_GROOVY))
    _write_unittest(tmp_path, "unittest/_torch/attention/test_gpu.py", "def test_x():\n    pass\n")
    _write_unittest(
        tmp_path,
        "unittest/_torch/attention/test_param.py",
        "import pytest\n"
        '@pytest.mark.parametrize("d", [pytest.param("cpu", marks=pytest.mark.cpu_only), "cuda"])\n'
        "def test_x(d):\n    pass\n",
    )
    _write_unittest(
        tmp_path,
        "unittest/_torch/attention/test_cpu.py",
        "import pytest\npytestmark = pytest.mark.cpu_only\ndef test_x():\n    pass\n",
    )
    return tmp_path


def _select(repo: Path, tests: list[str], **kwargs):
    test_db = repo / "tests/integration/test_lists/test-db"
    stages = parse_stages_from_groovy(repo / "jenkins/L0_Test.groovy", include_post_merge=True)
    return select_test_cases(tests, YAMLIndex.load(test_db), stages, repo_root=repo, **kwargs)


def _stages_by_test(selection) -> dict[str, list[str]]:
    result: dict[str, set[str]] = {}
    for match in selection.matches:
        result.setdefault(match.test_id, set()).update(match.stages)
    return {test: sorted(stages) for test, stages in result.items()}


def test_stage_family():
    assert stage_family("A10-PyTorch-2") == "A10-PyTorch"
    assert stage_family("GR100-PyTorch-PerfSanity-Post-Merge-1_of_4") == (
        "GR100-PyTorch-PerfSanity-Post-Merge"
    )


def test_select_routes_each_test_to_the_first_shard_of_its_stages(fake_repo: Path):
    selection = _select(
        fake_repo,
        [
            "unittest/_torch/attention/test_gpu.py::test_x",
            "unittest/_torch/attention/test_cpu.py::test_x",
            "unittest/_torch/modeling/test_modeling_llama.py::t",
            "accuracy/test_a.py::TestPost::test_x",
            "examples/test_e.py::test_y",
            "accuracy/test_multi.py::TestBig::test_z",
            "unittest/_torch/cpu_x86/test_cpu.py::t",
            "unittest/_torch/attention/test_param.py::test_x[cpu]",
            "unittest/_torch/attention/test_param.py::test_x[cuda]",
        ],
    )
    assert selection.errors == []
    assert _stages_by_test(selection) == {
        # GPU unit test: not the CPU stages, whose `-m cpu_only` would deselect it.
        "unittest/_torch/attention/test_gpu.py::test_x": ["A10-PyTorch-1"],
        # cpu_only unit test: only the CPU stages of both architectures.
        "unittest/_torch/attention/test_cpu.py::test_x": ["CPU-Generic-arm-1", "CPU-Generic-x86-1"],
        "unittest/_torch/modeling/test_modeling_llama.py::t": ["A10-PyTorch-1"],
        # Only a post_merge block lists it.
        "accuracy/test_a.py::TestPost::test_x": ["A10-PyTorch-Post-Merge-1"],
        # The block matches both; the pre-merge stage is preferred, perf stages never run.
        "examples/test_e.py::test_y": ["A10-PyTorch-1"],
        # Each parametrization goes only to the stages whose marker expression keeps it.
        "unittest/_torch/attention/test_param.py::test_x[cpu]": ["CPU-Generic-arm-1", "CPU-Generic-x86-1"],
        "unittest/_torch/attention/test_param.py::test_x[cuda]": ["A10-PyTorch-1"],
        # The default stage is preferred over its DeepSeek variant; OnDemand is never resolved.
        "accuracy/test_multi.py::TestBig::test_z": ["DGX_H100-4_GPUs-PyTorch-1"],
        # cpu: x86_64 keeps the arm CPU stage out.
        "unittest/_torch/cpu_x86/test_cpu.py::t": ["CPU-Generic-x86-1"],
    }  # fmt: skip


def test_select_reports_unmatched_tests(fake_repo: Path):
    selection = _select(
        fake_repo,
        [
            "unittest/_torch/modeling/test_modeling_qwen.py::t",
            "accuracy/test_a.py::TestM::test_fp8[tp1]",
        ],
        gpu_types=["DGX_H100"],
    )
    assert len(selection.errors) == 2
    assert selection.errors[0].startswith(
        "unittest/_torch/modeling/test_modeling_qwen.py::t: no test-db entry"
    )
    assert "with --gpu-type DGX_H100" in selection.errors[1]


def test_select_limits_the_number_of_stages(fake_repo: Path):
    selection = _select(
        fake_repo, ["examples/test_e.py::t", "accuracy/test_multi.py::TestBig"], max_stages=1
    )
    assert "more than the limit of 1" in selection.errors[-1]


def test_write_test_case_test_db(fake_repo: Path, tmp_path: Path):
    test_db = fake_repo / "tests/integration/test_lists/test-db"
    selection = _select(fake_repo, ["unittest/_torch/attention/test_gpu.py::test_x"])
    out = tmp_path / "out"
    write_test_case_test_db(test_db, out, selection.matches)
    assert sorted(p.name for p in out.iterdir()) == ["l0_a10.yml"]
    data = yaml.safe_load((out / "l0_a10.yml").read_text())
    assert data["version"] == "0.0.1"
    assert data["l0_a10"] == [
        {
            "condition": _TEST_DB["l0_a10.yml"]["l0_a10"][0]["condition"],
            "tests": ["unittest/_torch/attention/test_gpu.py::test_x TIMEOUT (60)"],
        }
    ]


def test_command(fake_repo: Path):
    tests_file = fake_repo / "cases.txt"
    tests_file.write_text("accuracy/test_a.py::TestPost::test_x\n")
    output_json = fake_repo / "decision.json"
    result = CliRunner().invoke(
        case_command.main,
        ["--tests-file", str(tests_file), "--repo-root", str(fake_repo), "--output-json", str(output_json)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    decision = json.loads(output_json.read_text())
    assert decision["affected_stages"] == ["A10-PyTorch-Post-Merge-1"]
    assert decision["affected_stage_split_counts"] == {"A10-PyTorch-Post-Merge-1": 1}
    assert decision["test_db_dir_override"] == "test_case_test_db"
    assert (fake_repo / "test_case_test_db/l0_a10.yml").is_file()

    tests_file.write_text("nope/test_x.py::t\n")
    result = CliRunner().invoke(
        case_command.main,
        ["--tests-file", str(tests_file), "--repo-root", str(fake_repo), "--output-json", str(output_json)],
    )  # fmt: skip
    assert result.exit_code == 1
    assert json.loads(output_json.read_text())["errors"]


def test_real_test_db_resolves_to_known_stages():
    """The first entry of l0_a10's first pre-merge block resolves to an A10 stage."""
    test_db = _REPO_ROOT / "tests/integration/test_lists/test-db"
    stages = parse_stages_from_groovy(
        _REPO_ROOT / "jenkins/L0_Test.groovy", include_post_merge=True
    )
    index = YAMLIndex.load(test_db)
    block = next(
        b
        for b in index.blocks
        if b.yaml_stem == "l0_a10" and (b.condition.get("terms") or {}).get("stage") == "pre_merge"
    )
    test_id = split_entry(block.tests[0])[0]
    selection = select_test_cases([test_id], index, stages, repo_root=_REPO_ROOT)
    assert selection.errors == []
    assert selection.affected_stages
    assert all(stage in stages for stage in selection.affected_stages)
    assert any(stage.startswith("A10-") for stage in selection.affected_stages)
