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

import pytest

from tensorrt_llm.evaluate.mmlu import MMLU


@pytest.mark.cpu_only
def test_mmlu_subsampling_is_repeatable_across_evaluators(tmp_path, monkeypatch):
    subjects = {"abstract_algebra": ["math"], "astronomy": ["physics"]}
    monkeypatch.setattr(MMLU, "SUBJECT_TO_SUBCATEGORIES", subjects)
    for split in ("dev", "test"):
        (tmp_path / split).mkdir()
        for subject in subjects:
            path = tmp_path / split / f"{subject}_{split}.csv"
            with path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                for row in range(12):
                    writer.writerow([f"{subject} {row}", "1", "2", "3", "4", "A"])

    evaluator = MMLU(str(tmp_path), num_samples=6, num_fewshot=0, random_seed=42)
    first_samples = list(evaluator.generate_samples())
    other = MMLU(str(tmp_path), num_samples=6, num_fewshot=0, random_seed=7)
    assert list(other.generate_samples()) != first_samples

    assert len(first_samples) == 6
    assert list(evaluator.generate_samples()) == first_samples
