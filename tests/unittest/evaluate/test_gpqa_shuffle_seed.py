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

import random
from pathlib import Path

import datasets
import pytest

from tensorrt_llm.evaluate.lm_eval_tasks.gpqa.cot_zeroshot_aa.utils import (
    process_docs,
)

pytestmark = pytest.mark.cpu_only


def test_gpqa_process_docs_does_not_reuse_cache_across_seeds(tmp_path: Path):
    rows = [
        {
            "Incorrect Answer 1": f"wrong1_{i}",
            "Incorrect Answer 2": f"wrong2_{i}",
            "Incorrect Answer 3": f"wrong3_{i}",
            "Correct Answer": f"right_{i}",
        }
        for i in range(8)
    ]
    ds_path = tmp_path / "gpqa_ds"
    datasets.Dataset.from_list(rows).save_to_disk(str(ds_path))

    ds = datasets.load_from_disk(str(ds_path))
    random.seed(123)
    res_123 = [row["choices"] for row in process_docs(ds)]

    ds_reloaded = datasets.load_from_disk(str(ds_path))
    random.seed(456)
    res_456 = [row["choices"] for row in process_docs(ds_reloaded)]

    assert res_123 != res_456

    ds_reloaded_2 = datasets.load_from_disk(str(ds_path))
    random.seed(456)
    res_456_repeat = [row["choices"] for row in process_docs(ds_reloaded_2)]
    assert res_456 == res_456_repeat

    # Repeated process_docs calls without re-seeding (e.g. lm_eval eval_docs) must match.
    ds_reloaded_3 = datasets.load_from_disk(str(ds_path))
    res_456_second_read = [row["choices"] for row in process_docs(ds_reloaded_3)]
    assert res_456 == res_456_second_read
