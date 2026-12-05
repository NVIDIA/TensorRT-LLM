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

from __future__ import annotations

import csv
import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import tensorrt_llm.evaluate.mmlu as mmlu_module
from tensorrt_llm.evaluate.mmlu import MMLU

pytestmark = pytest.mark.cpu_only


def _write_mmlu_fixture(root: Path, subject_test_counts: dict[str, int], dev_rows: int = 2) -> None:
    for split in ("dev", "test"):
        (root / split).mkdir(parents=True, exist_ok=True)
    for subject, test_rows in subject_test_counts.items():
        dev_path = root / "dev" / f"{subject}_dev.csv"
        with dev_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            for row in range(dev_rows):
                writer.writerow([f"{subject} dev {row}", "1", "2", "3", "4", "A"])

        test_path = root / "test" / f"{subject}_test.csv"
        with test_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            for row in range(test_rows):
                writer.writerow([f"{subject} test {row}", "1", "2", "3", "4", "A"])


@pytest.mark.parametrize(
    ("num_samples", "expected_total"),
    [
        (0, 0),
        (1, 1),
        (58, 58),
        (200, 200),
        (342, 342),
        (None, 57 * 8),
        (10_000, 57 * 8),
    ],
)
def test_mmlu_num_samples_enforces_total_limit_across_all_subjects(
    tmp_path: Path, num_samples: int | None, expected_total: int
) -> None:
    subject_counts = {subject: 8 for subject in MMLU.SUBJECT_TO_SUBCATEGORIES}
    _write_mmlu_fixture(tmp_path, subject_counts, dev_rows=1)

    evaluator = MMLU(dataset_path=str(tmp_path), num_samples=num_samples, num_fewshot=1)
    samples = list(evaluator.generate_samples())

    assert len(samples) == expected_total
    per_subject = Counter(sample[3] for sample in samples)
    if num_samples == 342:
        assert len(per_subject) == len(MMLU.SUBJECT_TO_SUBCATEGORIES)
        assert set(per_subject.values()) == {6}
    elif num_samples == 200:
        assert len(per_subject) == len(MMLU.SUBJECT_TO_SUBCATEGORIES)
        assert sorted(per_subject.values()) == [3] * 28 + [4] * 29
    elif num_samples == 58:
        assert len(per_subject) == len(MMLU.SUBJECT_TO_SUBCATEGORIES)
        assert sorted(per_subject.values()) == [1] * 56 + [2]
    elif num_samples == 1:
        assert list(per_subject.values()) == [1]


@pytest.mark.parametrize(
    ("num_samples", "expected_counts"),
    [
        (0, {}),
        (2, {"abstract_algebra": 1, "anatomy": 1}),
        (5, {"abstract_algebra": 1, "anatomy": 2, "astronomy": 2}),
        (6, {"abstract_algebra": 1, "anatomy": 3, "astronomy": 2}),
        (8, {"abstract_algebra": 1, "anatomy": 3, "astronomy": 4}),
        (20, {"abstract_algebra": 1, "anatomy": 3, "astronomy": 4}),
        (None, {"abstract_algebra": 1, "anatomy": 3, "astronomy": 4}),
    ],
)
def test_mmlu_num_samples_redistributes_unused_quota_for_uneven_subjects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    num_samples: int | None,
    expected_counts: dict[str, int],
) -> None:
    subjects = {
        "abstract_algebra": ["math"],
        "anatomy": ["health"],
        "astronomy": ["physics"],
    }
    monkeypatch.setattr(MMLU, "SUBJECT_TO_SUBCATEGORIES", subjects)
    _write_mmlu_fixture(
        tmp_path,
        {"abstract_algebra": 1, "anatomy": 3, "astronomy": 4},
        dev_rows=1,
    )

    evaluator = MMLU(dataset_path=str(tmp_path), num_samples=num_samples, num_fewshot=1)
    samples = list(evaluator.generate_samples())

    assert Counter(sample[3] for sample in samples) == Counter(expected_counts)
    assert len(samples) == sum(expected_counts.values())


def test_mmlu_negative_num_samples_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        MMLU(dataset_path=str(tmp_path), num_samples=-1)


def test_mmlu_compute_score_handles_partial_and_empty_subjects_without_nan_warnings(
    tmp_path: Path,
) -> None:
    evaluator = MMLU(dataset_path=str(tmp_path), num_samples=1, num_fewshot=1)
    fake_output = SimpleNamespace(outputs=[SimpleNamespace(text="A")])

    with (
        warnings.catch_warnings(record=True) as caught,
        mock.patch.object(mmlu_module.logger, "warning") as mock_warning,
    ):
        warnings.simplefilter("always", RuntimeWarning)
        partial_score = evaluator.compute_score([fake_output], ["A"], ["abstract_algebra"])
        assert mock_warning.call_count == 0
        empty_score = evaluator.compute_score([], [], None)

    assert partial_score == 100.0
    assert empty_score == 0.0
    mock_warning.assert_called_once()
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    with pytest.raises(ValueError, match="subjects"):
        evaluator.compute_score([fake_output], ["A"])
    with pytest.raises(ValueError, match="subjects"):
        evaluator.compute_score([fake_output], ["A"], None)
