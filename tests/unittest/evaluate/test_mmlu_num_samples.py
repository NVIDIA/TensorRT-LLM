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

import csv
from pathlib import Path

import pytest

from tensorrt_llm.evaluate.mmlu import MMLU

pytestmark = pytest.mark.cpu_only


def _write_mmlu_counts(root: Path, counts: dict[str, int]) -> None:
    dev_dir = root / "dev"
    test_dir = root / "test"
    dev_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    for subject in MMLU.SUBJECT_TO_SUBCATEGORIES:
        with open(dev_dir / f"{subject}_dev.csv", "w", newline="") as f:
            csv.writer(f).writerow([f"{subject} dev q", "a", "b", "c", "d", "A"])
        n = counts.get(subject, 0)
        with open(test_dir / f"{subject}_test.csv", "w", newline="") as f:
            writer = csv.writer(f)
            for idx in range(n):
                writer.writerow([f"{subject} q {idx}", "a", "b", "c", "d", "A"])


def test_mmlu_num_samples_respects_total_budget(tmp_path: Path):
    subjects = list(MMLU.SUBJECT_TO_SUBCATEGORIES.keys())
    counts = {s: 2 for s in subjects}
    _write_mmlu_counts(tmp_path / "even", counts)

    ev_one = MMLU(dataset_path=str(tmp_path / "even"), num_samples=1, num_fewshot=0)
    assert len(list(ev_one.generate_samples())) == 1

    ev_hundred = MMLU(
        dataset_path=str(tmp_path / "even"), num_samples=100, num_fewshot=0
    )
    assert len(list(ev_hundred.generate_samples())) == 100

    uneven_counts = {subjects[0]: 1, subjects[1]: 3, subjects[2]: 4}
    _write_mmlu_counts(tmp_path / "uneven", uneven_counts)
    ev_uneven = MMLU(
        dataset_path=str(tmp_path / "uneven"), num_samples=6, num_fewshot=0
    )
    assert len(list(ev_uneven.generate_samples())) == 6
