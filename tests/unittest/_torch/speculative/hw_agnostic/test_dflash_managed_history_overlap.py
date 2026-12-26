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
"""Check draft history publication across the context cap and overlapping steps."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.unified_draft_cache_worker import (
    UnifiedDraftCacheWorkerMixin,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
    KimiK3DSAHybridCacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.unified_draft_cache import (
    StandaloneDraftHistory,
)
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm.llmapi import DFlashDecodingConfig
from tensorrt_llm.mapping import Mapping


@pytest.mark.cpu_only
def test_overlapping_generation_steps_count_accepted_tokens_once_across_the_cap() -> None:
    class Worker(UnifiedDraftCacheWorkerMixin, DFlashWorker):
        pass

    manager = object.__new__(KimiK3DSAHybridCacheManager)
    manager.kv_cache_map = {7: SimpleNamespace(is_active=True, capacity=100, history_length=0)}
    manager.draft_history = {}
    manager._draft_dummy_request_ids = set()
    manager._pending_draft_history = deque()
    manager.draft_window_size = 4
    manager._standalone_draft_layer_ids = (61,)

    worker = Worker(DFlashDecodingConfig(max_draft_len=3), Mapping())
    worker._ctx_kv_manager = manager
    worker._managed_request_ids = (7,)
    worker._managed_snapshot_slots = torch.tensor([0])
    worker._dummy_slot = 1
    worker._max_ctx = 8
    worker._ctx_len = torch.tensor([7, 0])
    worker._ctx_position_offset = torch.zeros_like(worker._ctx_len)

    # Both steps run before either readback publishes its history.
    for accepted in (3, 2):
        worker._advance_ctx_len(torch.tensor([0]), torch.tensor([accepted]))
        worker.snapshot_managed_draft_history()

    assert len(manager._pending_draft_history) == 2
    for position in (10, 12):
        manager._pending_draft_history.popleft().publish()
        assert manager.get_draft_history(7) == StandaloneDraftHistory(4, position)
