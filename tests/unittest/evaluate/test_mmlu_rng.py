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


def _write_mmlu_fixture(root: Path, rows_per_subject: int = 12) -> None:
    dev_dir = root / "dev"
    test_dir = root / "test"
    dev_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    for subject in MMLU.SUBJECT_TO_SUBCATEGORIES:
        with open(dev_dir / f"{subject}_dev.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([f"{subject} dev q", "a", "b", "c", "d", "A"])
        with open(test_dir / f"{subject}_test.csv", "w", newline="") as f:
            writer = csv.writer(f)
            for idx in range(rows_per_subject):
                writer.writerow(
                    [f"{subject} test q {idx}", "a", "b", "c", "d", "A"]
                )


def test_mmlu_subsampling_isolated_from_interleaved_evaluators(tmp_path: Path):
    _write_mmlu_fixture(tmp_path, rows_per_subject=12)

    ev_a = MMLU(
        dataset_path=str(tmp_path),
        num_samples=114,
        num_fewshot=0,
        random_seed=42,
    )
    first_pass = [sample[0] for sample in ev_a.generate_samples()]

    ev_b = MMLU(
        dataset_path=str(tmp_path),
        num_samples=114,
        num_fewshot=0,
        random_seed=7,
    )
    _ = list(ev_b.generate_samples())

    second_pass = [sample[0] for sample in ev_a.generate_samples()]
    assert len(first_pass) == 114
    assert first_pass == second_pass
