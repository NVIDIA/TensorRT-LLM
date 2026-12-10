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
"""GPU tests of the device memory that the rank failure restore measures."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.rank_failure_memory import StartupMemory

MIB = 1 << 20


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_serving_allocation_leaves_free_to_keep_unchanged():
    """Check that memory allocated through PyTorch, as a grown attention workspace, is not owed."""
    startup_memory = StartupMemory(kv_cache_quota=64 * MIB)
    pool = SimpleNamespace(gpu_quota=startup_memory.kv_cache_quota)
    before = startup_memory.free_to_keep(pool, 0)
    workspace = torch.empty(512 * MIB, dtype=torch.int8, device="cuda")
    after = startup_memory.free_to_keep(pool, 0)
    del workspace
    # The driver's own mappings move free memory by a few MiB.
    assert abs(after - before) < 64 * MIB
