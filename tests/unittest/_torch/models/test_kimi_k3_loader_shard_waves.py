# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU coverage for local-rank coordination during Kimi K3 expert loading."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock

import pytest

from tensorrt_llm._torch.models.modeling_kimi_k3_loader import _load_shared_expert_shard_waves


@pytest.mark.cpu_only
def test_expert_shard_pages_remain_until_both_local_ranks_finish() -> None:
    file_jobs = [(f"shard-{index}", []) for index in range(5)]
    loaded: dict[str, set[int]] = {name: set() for name, _ in file_jobs}
    dropped: dict[str, int] = {name: 0 for name, _ in file_jobs}
    lock = Lock()
    barrier = Barrier(2)

    def load_rank(rank: int) -> None:
        def load_file(name: str, jobs: list) -> None:
            with lock:
                assert not dropped[name]
                loaded[name].add(rank)

        def drop_file_pages(name: str) -> None:
            with lock:
                assert loaded[name] == {0, 1}
                dropped[name] += 1

        _load_shared_expert_shard_waves(file_jobs, load_file, drop_file_pages, barrier.wait)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(load_rank, (0, 1)))

    assert all(count == 2 for count in dropped.values())
