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
"""Tests for the worker lookup of tests/integration/defs/unittest_workers.py."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_MODULE_PATH = Path(__file__).resolve().parents[2] / "integration/defs/unittest_workers.py"


def _load_unittest_workers():
    """Load the module by path: importing the defs package imports torch."""
    name = "_unittest_workers_under_test"
    spec = importlib.util.spec_from_file_location(name, _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


uw = _load_unittest_workers()

_GPU = "NVIDIA B200"
_SINGLE_GPU_STAGE = "DGX_B200-PyTorch-1"
_MULTI_GPU_STAGE = "DGX_B200-4_GPUs-PyTorch-1"


def _rows(*specs):
    return [
        uw.WorkerRow(case=case, gpu=gpu, workers=workers, line=line)
        for line, (case, gpu, workers) in enumerate(specs, start=2)
    ]


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("unittest/_torch/attention", "unittest/_torch/attention"),
        (
            "unittest/_torch/attention --ignore=unittest/_torch/attention/sparse/test_a.py"
            " --ignore=unittest/_torch/attention/sparse/msa/test_b.py",
            "unittest/_torch/attention",
        ),
        (
            "unittest/_torch/modeling_v2 --ignore=unittest/_torch/modeling_v2/comm -k gpu",
            "unittest/_torch/modeling_v2 -k gpu",
        ),
        (
            'unittest/trt/attention/test_gpt_attention.py -k "partition0"',
            'unittest/trt/attention/test_gpt_attention.py -k "partition0"',
        ),
    ],
)
def test_config_key_strips_only_ignore_arguments(case: str, expected: str) -> None:
    assert uw.config_key(case) == expected


def test_entry_row_matches_the_entry_without_ignore_arguments() -> None:
    rows = _rows(("unittest/_torch/attention", _GPU, 4))
    case = "unittest/_torch/attention --ignore=unittest/_torch/attention/sparse"

    assert uw.find_row(rows, _GPU, case, _MULTI_GPU_STAGE) is rows[0]
    assert uw.find_row(rows, _GPU, "unittest/_torch/attention/test_a.py", None) is None
    assert uw.find_row(rows, "NVIDIA GB300", case, _SINGLE_GPU_STAGE) is None


@pytest.mark.parametrize(
    "case",
    [
        "unittest/_torch/kernels/parallel/test_a.py",
        "unittest/_torch/kernels/parallel/test_a.py::test_b[1]",
        'unittest/_torch/kernels/parallel/sub -k "not slow"',
        "unittest/_torch/kernels/parallel/test_a.py -m post_merge",
        "unittest/_torch/kernels/parallel/test_a.py unittest/_torch/kernels/parallel/test_b.py",
    ],
)
def test_subtree_row_covers_entries_below_its_directory(case: str) -> None:
    rows = _rows(("unittest/_torch/kernels/parallel/**", _GPU, 16))

    assert uw.find_row(rows, _GPU, case, _SINGLE_GPU_STAGE) is rows[0]
    assert uw.find_row(rows, _GPU, case, None) is rows[0]


@pytest.mark.parametrize(
    "case",
    [
        "unittest/_torch/kernels/parallel_hw_agnostic/test_a.py",
        "unittest/_torch/kernels/parallel/test_a.py unittest/_torch/misc/test_b.py",
        "unittest/_torch/kernels",
    ],
)
def test_subtree_row_skips_entries_outside_its_directory(case: str) -> None:
    rows = _rows(("unittest/_torch/kernels/parallel/**", _GPU, 16))

    assert uw.find_row(rows, _GPU, case, _SINGLE_GPU_STAGE) is None


@pytest.mark.parametrize(
    "case",
    [
        "unittest/_torch/visual_gen",
        "unittest/_torch/visual_gen/",
        "unittest/_torch/visual_gen --ignore=unittest/_torch/visual_gen/test_a.py",
    ],
)
@pytest.mark.parametrize("stage", [_SINGLE_GPU_STAGE, _MULTI_GPU_STAGE, None])
def test_subtree_row_covers_the_entry_of_its_directory_on_all_stages(case: str, stage: str) -> None:
    rows = _rows(("unittest/_torch/visual_gen/**", _GPU, 8))

    assert uw.find_row(rows, _GPU, case, stage) is rows[0]


@pytest.mark.parametrize("stage", [_MULTI_GPU_STAGE, "GB200-8_GPUs-2_Nodes-PyTorch-Post-Merge-1"])
def test_subtree_row_skips_entries_below_it_on_multi_gpu_stages(stage: str) -> None:
    rows = _rows(("unittest/_torch/kernels/parallel/**", _GPU, 16))

    assert uw.find_row(rows, _GPU, "unittest/_torch/kernels/parallel/test_a.py", stage) is None


def test_entry_row_overrides_a_subtree_row() -> None:
    rows = _rows(
        ("unittest/_torch/kernels/parallel/**", _GPU, 16),
        ("unittest/_torch/kernels/parallel/test_slow.py", _GPU, 1),
    )

    assert (
        uw.find_row(rows, _GPU, "unittest/_torch/kernels/parallel/test_slow.py", _SINGLE_GPU_STAGE)
        is rows[1]
    )
    assert (
        uw.find_row(rows, _GPU, "unittest/_torch/kernels/parallel/test_fast.py", _SINGLE_GPU_STAGE)
        is rows[0]
    )


def test_deepest_subtree_row_applies() -> None:
    rows = _rows(
        ("unittest/_torch/**", _GPU, 2),
        ("unittest/_torch/kernels/parallel/**", _GPU, 16),
        ("unittest/_torch/kernels/**", _GPU, 8),
    )

    def find(case):
        return uw.find_row(rows, _GPU, case, _SINGLE_GPU_STAGE)

    assert find("unittest/_torch/kernels/parallel/test_a.py") is rows[1]
    assert find("unittest/_torch/kernels/serial/test_a.py") is rows[2]
    assert find("unittest/_torch/misc") is rows[0]


def test_only_a_path_without_arguments_is_a_subtree_row() -> None:
    (subtree, entry) = _rows(
        ("unittest/_torch/kernels/**", _GPU, 8),
        ("unittest/_torch/models --ignore-glob=unittest/_torch/models/**", _GPU, 4),
    )

    assert subtree.subtree == "unittest/_torch/kernels"
    assert entry.subtree is None


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("DGX_H100-4_GPUs-PyTorch-Others-1", True),
        ("GB200-8_GPUs-2_Nodes-PyTorch-1", True),
        ("DGX_B300-PyTorch-2", False),
        ("CPU-Generic-x86-1", False),
        (None, False),
    ],
)
def test_is_multi_gpu_stage(stage, expected: bool) -> None:
    assert uw.is_multi_gpu_stage(stage) is expected


def test_read_rows_reads_quoted_cases_and_line_numbers(tmp_path: Path) -> None:
    path = tmp_path / "workers.csv"
    path.write_text(
        "unittest_case_name,gpu,parallel_factor,comment\n"
        "unittest/a/**,NVIDIA B200,16,\n"
        '"unittest/b.py -k ""x or y""",NVIDIA B200,2,two workers\n',
        encoding="utf-8",
    )

    rows = uw.read_rows(str(path))

    assert rows == [
        uw.WorkerRow(case="unittest/a/**", gpu="NVIDIA B200", workers=16, line=2),
        uw.WorkerRow(case='unittest/b.py -k "x or y"', gpu="NVIDIA B200", workers=2, line=3),
    ]
    assert uw.entry_paths(rows[1].case) == ["unittest/b.py"]


@pytest.mark.parametrize(
    "row", ["unittest/a,NVIDIA B200,four,", ",NVIDIA B200,4,", "unittest/a,,4,"]
)
def test_read_rows_rejects_incomplete_rows(tmp_path: Path, row: str) -> None:
    path = tmp_path / "workers.csv"
    path.write_text(f"unittest_case_name,gpu,parallel_factor,comment\n{row}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"workers\.csv:2"):
        uw.read_rows(str(path))
