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

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.unified_draft_cache_worker import (
    UnifiedDraftCacheWorkerMixin,
)
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm.llmapi import DFlashDecodingConfig
from tensorrt_llm.mapping import Mapping


class _Worker(UnifiedDraftCacheWorkerMixin, DFlashWorker):
    pass


@pytest.mark.cpu_only
def test_windowed_history_counts_accepted_tokens_once_across_the_context_cap():
    pending = []
    published = {}
    manager = SimpleNamespace(
        has_standalone_draft_cache=True,
        draft_window_size=4,
        kv_cache_map={7: SimpleNamespace(is_active=True)},
        queue_draft_history_update=pending.append,
        get_draft_history=published.get,
        set_draft_history=lambda rid, length, position: published.update(
            {rid: SimpleNamespace(valid_length=length, position=position)}
        ),
    )
    worker = _Worker(DFlashDecodingConfig(max_draft_len=3), Mapping())
    worker._ctx_kv_manager = manager
    worker._managed_request_ids = (7,)
    worker._managed_snapshot_slots = torch.tensor([0])
    worker._dummy_slot = 1
    worker._max_ctx = 8
    worker._ctx_len = torch.tensor([7, 0])
    worker._ctx_position_offset = torch.zeros_like(worker._ctx_len)

    # The second step runs before the manager publishes the first snapshot.
    for accepted in (3, 2):
        worker._advance_ctx_len(torch.tensor([0]), torch.tensor([accepted]))
        worker.snapshot_managed_draft_history()

    assert len(pending) == 2
    for update, expected in zip(pending, (10, 12)):
        update.publish()
        assert (published[7].valid_length, published[7].position) == (4, expected)
